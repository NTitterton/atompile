"""Freeze extra science tasks with inverse-square-root weighting by source and answer."""

from __future__ import annotations

import argparse
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

from atompile.curriculum import examples, write
from atompile.fetch import atomic_json, digest
from atompile.tasks import Example, seed, split_for
from nanollm.posttrain.text import MODELS, Encoding


def select(folder, report, split, quotas, exclude, namespace):
    """Hash order within each stratum, then interleave proportional to sqrt(size)."""
    files = [name for name in sorted(report["files"]) if name.split("/")[0] == split]
    if not files:
        raise ValueError("No files in the requested split")
    buckets = defaultdict(list)
    present = set()
    for part, name in enumerate(files):
        if Path(name).parts != (split, Path(name).name):
            raise ValueError("Unexpected input path")
        path = folder / name
        info = report["files"][name]
        if digest(path) != info["sha256"]:
            raise ValueError("Curriculum file changed")
        t = pq.read_table(path, columns=["id", "task", "answer", "source", "prompt"])
        if len(t) != info["rows"]:
            raise ValueError("Wrong input count")
        lengths = pc.utf8_length(t["prompt"]).to_numpy()
        for i, (key, kind, answer, source) in enumerate(
            zip(*(t[k].to_pylist() for k in ("id", "task", "answer", "source")), strict=True)
        ):
            if key in exclude:
                if exclude[key] != split:
                    raise ValueError("A previous question crossed chemical splits")
                present.add(key)
                continue
            if kind not in quotas or (kind == "energy" and lengths[i] >= 730):
                continue
            buckets[kind, answer, source].append((seed(namespace + "/" + key), part, i))
    group = defaultdict(list)
    for (kind, _, _), data in sorted(buckets.items()):
        quota = quotas[kind]
        count = len(data)
        top = heapq.nsmallest(quota, data)
        group[kind].extend(
            ((i + 0.5) / count**0.5, priority, part, offset)
            for i, (priority, part, offset) in enumerate(top)
        )
    by_file = defaultdict(list)
    for kind, n in quotas.items():
        chosen = heapq.nsmallest(n, group[kind])
        if not chosen:
            raise ValueError(f"Missing required task {kind}")
        for _, _, part, offset in chosen:
            by_file[part].append(offset)
    records = []
    for index, take in sorted(by_file.items()):
        t = pq.read_table(folder / files[index]).take(sorted(take))
        for row in t.to_pylist():
            ex = Example.read(row)
            if ex.split != split or split_for(ex.group) != split:
                raise ValueError("Inconsistent composition split")
            records.append(ex)
    records.sort(key=lambda ex: seed("order/" + namespace + "/" + ex.id))
    return records, present


def freeze(config, source, report, trial, dest):
    data = json.loads(report.read_bytes())
    settings = json.loads(config.read_bytes())
    codecs = {k: Encoding(k) for k in MODELS}
    previous = {}
    groups = {}
    sources = set()
    for role in ("train", "validation"):
        for ex in examples([trial / "science" / (role + ".parquet")]):
            if groups.setdefault(ex.group, role) != role or ex.id in previous:
                raise ValueError("Existing science split collision")
            previous[ex.id] = role
            sources.add((ex.source, ex.object, ex.source_rows))
    stats = dict(
        version=settings["version"],
        curriculum=digest(report),
        recipe=digest(config),
        comparison_questions=len(previous),
    )
    same = set()
    ids = set(previous)
    for split, quotas in settings["science"].items():
        rows, present = select(source, data, split, quotas, previous, settings["version"])
        # On different CPUs, a tied neighbor order can change a prompt hash.
        # Do not count the same source observation again in the continuation.
        selected = len(rows)
        rows = [ex for ex in rows if (ex.source, ex.object, ex.source_rows) not in sources]
        same.update(present)
        for ex in rows:
            if groups.setdefault(ex.group, split) != split or ex.id in ids:
                raise ValueError("Questions or groups overlap across splits")
            ids.add(ex.id)
        path = dest / (split + ".parquet")
        write(rows, path)
        tokens = {}
        for key, codec in codecs.items():
            counts = [len(codec.prompt(ex.prompt)) for ex in rows]
            for action in {a for ex in rows for a in ex.actions}:
                codec.single(action)
            tokens[key] = dict(total=sum(counts), maximum=max(counts))
        stats[split] = dict(
            rows=len(rows),
            repeated_observations_removed=selected - len(rows),
            tasks=Counter(r.task for r in rows),
            sources=Counter(r.source for r in rows),
            groups=len({r.group for r in rows}),
            sha256=digest(path),
            tokens=tokens,
        )
        print(split, len(rows), dict(stats[split]["tasks"]), tokens, flush=True)
    stats["comparison_prompts_present"] = len(same)
    stats["comparison_prompts_outside_expanded_pool"] = len(previous) - len(same)
    atomic_json(dest / "manifest.json", stats)
    print("Previously frozen prompts also present in expanded pool", len(same), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--config", type=Path, default=Path("configs/continuation.json"))
    p.add_argument("--trial", type=Path, default=Path(".local/trial"))
    p.add_argument("--dest", type=Path, default=Path(".local/trial/extra"))
    args = p.parse_args()
    freeze(args.config, args.source, args.report, args.trial, args.dest)
