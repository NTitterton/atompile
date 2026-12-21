"""Check which test questions use chemical systems outside placement supervision."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import formulas
import science_scores as scores

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from atompile.tasks import split_for

CLASSES = ("same_task", "other_task", "new_system")


def exposure(data):
    ids = set()
    groups = set()
    pair = Counter()
    for b in data.batches(
        "science_examples", "train", columns=["id", "task", "group", "split"], batch_size=2048
    ):
        for r in b.to_pylist():
            if (
                r["id"] in ids
                or r["task"] not in scores.NAMES
                or r["split"] != "train"
                or split_for(r["group"]) != "train"
            ):
                raise ValueError("Placement training records changed")
            ids.add(r["id"])
            groups.add(r["group"])
            pair[formulas.system(r["group"]), r["task"]] += 1
    return pair, ids, groups


def category(freq, systems, row):
    key = formulas.system(row["group"])
    if (key, row["task"]) in freq:
        return "same_task"
    if key in systems:
        return "other_task"
    return "new_system"


def describe(items):
    groups = defaultdict(list)
    for r in items:
        groups[r["group"]].append(r)
    stats = dict(
        questions=len(items),
        formulas=len(groups),
        systems=len({formulas.system(g) for g in groups}),
        sources=len({r["source"] for r in items}),
        expected_uniform=round(math.fsum(1 / len(r["menu"]) for r in items), 8),
    )
    for p in scores.POLICIES:
        correct = [sum(r[p] == r["answer"] for r in rs) for rs in groups.values()]
        stats[p] = sum(correct)
        stats[p + "_macro_formula"] = (
            round(
                math.fsum(n / len(rs) for rs, n in zip(groups.values(), correct, strict=True))
                / len(groups),
                8,
            )
            if groups
            else None
        )
    return stats


def build(rows, training, ids, groups):
    systems = {s for s, _ in training}
    bins = defaultdict(list)
    for r in rows:
        if (
            r["id"] in ids
            or r["group"] in groups
            or split_for(r["group"]) != "test"
            or r["task"] not in scores.NAMES
        ):
            raise ValueError("Test question shared with training or misassigned")
        b = category(training, systems, r)
        bins[r["task"], b].append(r)
    detail = []
    for task in scores.NAMES:
        for k in CLASSES:
            detail.append(dict(task=task, exposure=k, **describe(bins[task, k])))
    overall = {k: describe([r for t in scores.NAMES for r in bins[t, k]]) for k in CLASSES}
    return dict(
        training_questions=len(ids),
        training_formulas=len(groups),
        training_systems=len(systems),
        test=describe(rows),
        exposure=overall,
    ), detail


def run(data, predictions, out):
    report = scores.PROJECT / "science-scores.json"
    frozen = json.loads(report.read_text())
    rows, _, _, proof = scores.inputs(data, predictions)
    stats, detail = build(rows, *exposure(data))
    if (
        data.sha256 != frozen["snapshot"]
        or stats["training_questions"] != 37201
        or len(rows) != len({r["id"] for r in rows})
        or any(
            proof["results"][p]["predictions_sha256"] != frozen["predictions"][p]
            or stats["test"][p] != frozen["headline"][p + "_correct"]["correct"]
            or sum(r[p] for r in detail) != stats["test"][p]
            for p in scores.POLICIES
        )
    ):
        raise ValueError("Science test or scoring receipt changed")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "science-transfer.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(detail[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(detail)
    atomic_json(
        out / "science-transfer.json",
        dict(
            version="science-transfer-v1",
            snapshot=data.sha256,
            predictions=frozen["predictions"],
            scores=digest(report),
            csv_sha256=digest(path),
            **stats,
        ),
    )
    print("systems", stats["training_systems"], stats["test"]["systems"])
    print("test", [(k, v["questions"], v["self_play"]) for k, v in stats["exposure"].items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--predictions", type=Path, default=Path("runs/continuation/gpt-oss/test"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(d.resolve()) for d in (a.root, a.predictions)):
        p.error("Choose an output path outside the datasets and saved predictions")
    pin = json.loads((scores.PROJECT / "science-scores.json").read_text())["snapshot"]
    run(Snapshot(a.root, sha256=pin), a.predictions, a.out)
