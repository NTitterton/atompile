"""Recreate both retrieval runs from a standalone Matched Science snapshot."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import matched_neighbors as baseline

from atompile import exam, grade, science_rules
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot


def frames(dataset, name, split):
    for batch in dataset.batches(name, split, batch_size=2048):
        yield from batch.to_pylist()


def assess(dataset, split, work):
    folder = work / split
    test = exam.create(
        dataset.root, folder, sections=("science",), split=split, sha256=dataset.sha256
    )
    answers = work / (split + ".jsonl")
    receipt = work / (split + ".json")
    baseline.answer(dataset, folder / "prompts.jsonl", answers, receipt)
    score = grade.score(folder, answers, sha256=test["sha256"])
    outputs = {r["id"]: r["answer"] for r in map(json.loads, answers.read_text().splitlines())}
    meta = json.loads(receipt.read_bytes())["readings"]
    train = {r["id"]: r for r in frames(dataset, "matched_keys", "train")}
    matches = []
    stats = defaultdict(Counter)
    by_task = defaultdict(Counter)
    blocks = defaultdict(Counter)
    chosen = defaultdict(set)
    keys = frames(dataset, "matched_keys", split)
    for q, k in zip(frames(dataset, "matched_questions", split), keys, strict=True):
        i = k["id"]
        ans = outputs.pop(i)
        r = meta.pop(i)
        t = k["task"]
        origin = train[r["uid"]] if r["uid"] else None
        if i != q["id"] or (origin and (origin["task"] != t or origin["group"] == k["group"])):
            raise ValueError("Bad retrieval")
        good = ans == k["answer"]
        same = r["distance"] == 0
        missing_target = False
        if t == "species":
            _, actions, options = science_rules.parts(q["prompt"][0]["content"])
            missing_target = options[actions.index(k["answer"])] in r["missing"]
        if same:
            matches.append(dict(id=i, training=r["uid"], task=t, correct=good))
        data = dict(
            questions=1,
            correct=int(good),
            exact=int(same),
            any_missing=int(bool(r["missing"])),
            target_missing=int(missing_target),
            low_rank=int(t == "force" and r["rank"] != 3),
        )
        stats[t, k["source"]].update(data)
        by_task[t].update(data)
        blocks[t][k["block"]] += int(good)
        if origin:
            chosen[t].add(r["uid"])
    if outputs or meta or sum(s["questions"] for s in stats.values()) != score["questions"]:
        raise ValueError("Mismatched answer counts")
    for task, c in by_task.items():
        result = score["science"]["tasks"][task]
        if any(c[k] != result[k] for k in ("questions", "correct")):
            raise ValueError("Scorers disagree")
    return dict(
        score=score,
        receipt=digest(receipt),
        exact=matches,
        tasks={
            t: dict(
                **d,
                retrieved=len(chosen[t]),
                blocks_by_correct={
                    str(k): n for k, n in sorted(Counter(blocks[t].values()).items())
                },
            )
            for t, d in sorted(by_task.items())
        },
        by_source=[dict(task=t, source=s, **d) for (t, s), d in sorted(stats.items())],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=baseline.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("reports/matched-neighbors.json"))
    a = p.parse_args()
    cfg = json.loads(baseline.CFG.read_bytes())
    data = Snapshot(a.data, sha256=cfg["dataset"])
    if a.out.resolve().is_relative_to(data.root):
        p.error("Keep the report separate")
    with tempfile.TemporaryDirectory() as d:
        body = {k: assess(data, k, Path(d)) for k in ("validation", "test")}
    atomic_json(
        a.out, dict(config=digest(baseline.CFG), script=digest(Path(baseline.__file__)), **body)
    )
    print(digest(a.out), body["test"]["tasks"])
