"""Measure full prompt and target lengths without opening any language-model weights."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq

from atompile import mix, preferences, sft
from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from nanollm.posttrain.supervised import MODELS, CompletionEncoder, PreferenceEncoder


class Sizes:
    def __init__(self):
        self.counts = Counter()
        self.loss = Counter()

    def add(self, n, targets):
        if not 1 <= targets < n:
            raise ValueError("Invalid target mask")
        self.counts[n] += 1
        self.loss[targets] += 1

    def describe(self):
        n = sum(self.counts.values())

        def percentile(p):
            k = math.ceil(n * p / 100)
            for size, c in sorted(self.counts.items()):
                k -= c
                if k <= 0:
                    return size
            raise ValueError("Empty table")

        return dict(
            rows=n,
            tokens=sum(k * c for k, c in self.counts.items()),
            supervised_tokens=sum(k * c for k, c in self.loss.items()),
            targets=dict(sorted((str(k), c) for k, c in self.loss.items())),
            p50=percentile(50),
            p95=percentile(95),
            p99=percentile(99),
            maximum=max(self.counts),
            longer_than={
                str(b): sum(c for k, c in self.counts.items() if k > b)
                for b in (256, 512, 1024, 2048, 4096, 8192)
            },
        )


def summarize(model, encode, total, sets, tasks):
    return dict(
        model=model,
        revision=encode.codec.revision,
        tokenizer=encode.sha256,
        total=total.describe(),
        config={k: v.describe() for k, v in sorted(sets.items())},
        tasks={k: v.describe() for k, v in sorted(tasks.items())},
    )


def measure_mix(root, sha256, model, encode):
    path = root / "train.jsonl"
    info = json.loads((root / "selection.json").read_bytes())
    if (
        info["version"] != mix.VERSION
        or info["sha256"] != sha256
        or digest(path) != sha256
        or path.stat().st_size != info["bytes"]
    ):
        raise ValueError("Different mix of training rows")
    expected = {
        (family, task): row["selected"]
        for family, parts in info["groups"].items()
        for task, row in parts.items()
    }
    counts = Counter()
    total = Sizes()
    sets, tasks = defaultdict(Sizes), defaultdict(Sizes)
    with path.open("rb") as stream:
        rows = map(json.loads, stream)
        while block := list(islice(rows, 256)):
            batch = {k: [x[k] for x in block] for k in ("prompt", "completion")}
            for row, (ids, start) in zip(block, encode.sequences(batch), strict=True):
                family, task = row["family"], row["task"]
                counts[family, task] += 1
                for scope in (total, sets[family], tasks[task]):
                    scope.add(len(ids), len(ids) - start)
    if not counts or counts != expected or counts.total() != info["selected"]:
        raise ValueError("Incorrect training mix counts")
    return dict(train_jsonl=sha256, **summarize(model, encode, total, sets, tasks))


def audit(root, sha256, model, checkpoints, *, pairs=False):
    if digest(root / "manifest.json") != sha256:
        raise ValueError("Different training snapshot")
    meta = json.loads((root / "manifest.json").read_bytes())
    edition = preferences if pairs else sft
    encode = (PreferenceEncoder if pairs else CompletionEncoder)(model, root=checkpoints)
    total = Sizes()
    sets = defaultdict(Sizes)
    tasks = defaultdict(Sizes)
    counts = Counter()
    for key, row in sorted(meta["files"].items()):
        if "config" not in row:
            continue
        family = row["config"]
        if (
            family not in edition.SETS
            or row["split"] != "train"
            or Path(key).parent != Path("data", family, "train")
        ):
            raise ValueError("Unexpected table")
        table = pq.ParquetFile(referenced(root, meta["files"], key))
        if not table.schema_arrow.equals(edition.SCHEMA) or table.metadata.num_rows != row["rows"]:
            raise ValueError("Unexpected training file contents")
        columns = ["prompt", "chosen", "rejected"] if pairs else ["task", "prompt", "completion"]
        for chunk in table.iter_batches(columns=columns, batch_size=256, use_threads=False):
            batch = chunk.to_pydict()
            if pairs:
                data = encode(batch)
                for label in ("chosen", "rejected"):
                    for q, a in zip(data["prompt_ids"], data[label + "_ids"], strict=True):
                        for scope in (total, sets[family], tasks[label]):
                            scope.add(len(q) + len(a), len(a))
            else:
                for name, (ids, start) in zip(batch["task"], encode.sequences(batch), strict=True):
                    for scope in (total, sets[family], tasks[name]):
                        scope.add(len(ids), len(ids) - start)
            counts[family] += len(chunk)
        if counts[family] % 250000 == 0 or counts[family] == meta["counts"][family]["train"]:
            print(model, family, counts[family], flush=True)
    if {k: {"train": n} for k, n in counts.items()} != meta["counts"]:
        raise ValueError("Incomplete training files")
    return dict(snapshot=sha256, **summarize(model, encode, total, sets, tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument(
        "--sha256", required=True, help="Digest of manifest.json or, with --mix, train.jsonl"
    )
    p.add_argument("--checkpoints", type=Path, default=Path(".local/checkpoints"))
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--report", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--mix", action="store_true", help="Measure a directory from atompile mix")
    mode.add_argument(
        "--preferences",
        action="store_true",
        help="Check the two responses and count both full sequences per duel",
    )
    a = p.parse_args()
    if a.report and a.report.resolve().is_relative_to(a.snapshot.resolve()):
        p.error("Keep reports outside the source snapshot")
    info = {}
    for name in a.models:
        if a.mix:
            encoder = CompletionEncoder(name, root=a.checkpoints)
            info[name] = measure_mix(a.snapshot, a.sha256, name, encoder)
        else:
            info[name] = audit(a.snapshot, a.sha256, name, a.checkpoints, pairs=a.preferences)
        print(name, info[name]["total"], flush=True)
    if a.report:
        atomic_json(a.report, info)
