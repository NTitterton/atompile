"""Compare the science checkpoints to simple answers using only visible prompt fields."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import science_scores as scores

from atompile import exam, science_rules
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from atompile.tasks import Example, split_for
from nanollm.gears.tournament import fingerprint

META = scores.PROJECT / "science-scores.json"
PRIORS = "science-priors.json"
SUMMARY = "science-controls.json"
TABLE = "science-controls.csv"


def priors(snapshot):
    offered, correct, phonon = Counter(), Counter(), Counter()
    votes = defaultdict(Counter)
    seen = set()
    tasks = Counter()
    for r in exam._rows(snapshot, scores.HOLDOUT, "train"):
        ex = Example.read(r)
        if ex.id in seen or split_for(ex.group) != "train":
            raise ValueError("Changed or repeated training record")
        seen.add(ex.id)
        tasks[ex.task] += 1
        if ex.task not in ("species", "population", "phonon"):
            continue
        _, letters, options = science_rules.parts(ex.prompt)
        if letters != ex.actions:
            raise ValueError("Mismatched actions")
        i = letters.index(ex.answer)
        if ex.task == "species":
            offered.update(options)
            correct[options[i]] += 1
        elif ex.task == "population":
            elements = science_rules.centers(options)
            votes[science_rules.pairkey(elements)][elements[i]] += 1
        else:
            phonon[options[i]] += 1
    if (
        len(seen) != 25001
        or tasks["species"] != sum(correct.values())
        or sum(offered.values()) != tasks["species"] * 4
        or tasks["population"] != sum(sum(row.values()) for row in votes.values())
        or tasks["phonon"] != sum(phonon.values())
    ):
        raise ValueError("Incomplete training counts")
    return dict(
        source=snapshot.files["data/continuation_science/train/train.parquet"]["sha256"],
        ids=fingerprint(sorted(seen)),
        tasks=dict(tasks),
        counts=dict(
            offered=dict(offered),
            correct=dict(correct),
            comparisons={k: dict(v) for k, v in votes.items()},
            phonon=dict(phonon),
        ),
    )


def grade(data, split, counts, model=None):
    predictions = {}
    keys = {}
    for q, key in exam._labels(data, split):
        tied, stratum = science_rules.choose(q, counts)
        uid = q["id"]
        if uid in predictions:
            raise ValueError("Duplicate public question")
        predictions[uid] = (q["task"], stratum, tied)
        keys[uid] = key["answer"]
    if model is not None and set(model) != predictions.keys():
        raise ValueError("Inconsistent question sets")
    rows = []
    for uid, (task, stratum, tied) in predictions.items():
        gold = keys[uid]
        r = dict(id=uid, task=task, stratum=stratum, best=tied, answer=gold)
        if model is not None:
            x = model[uid]
            if x["task"] != task or x["answer"] != gold:
                raise ValueError("Task changed or incorrect force alignment")
            r.update({k: x[k] for k in scores.POLICIES})
        rows.append(r)
    return rows


def describe(rows):
    if not rows:
        raise ValueError("Empty group")
    valid = [r["best"][0] == r["answer"] for r in rows]
    fixed = sum(valid)
    total = dict(
        questions=len(rows),
        rule_correct=fixed,
        ties=sum(len(r["best"]) > 1 for r in rows),
        random_tie_expected=math.fsum((r["answer"] in r["best"]) / len(r["best"]) for r in rows),
    )
    if "self_play" in rows[0]:
        for policy in scores.POLICIES:
            total[policy + "_correct"] = sum(r[policy] == r["answer"] for r in rows)
        total.update(
            same_answer=sum(r["self_play"] == r["best"][0] for r in rows),
            both_correct=sum(
                v and r["self_play"] == r["answer"] for r, v in zip(rows, valid, strict=True)
            ),
        )
        total["rule_only"] = fixed - total["both_correct"]
        total["model_only"] = total["self_play_correct"] - total["both_correct"]
        total["neither"] = len(rows) - fixed - total["model_only"]
    return total


def summary(rows):
    tasks = {}
    groups = []
    for task, method in science_rules.METHODS.items():
        section = [r for r in rows if r["task"] == task]
        tasks[task] = dict(method=method, **describe(section))
        for group in sorted({r["stratum"] for r in section}):
            subset = [r for r in section if r["stratum"] == group]
            groups.append(dict(task=task, group=group, **describe(subset)))
    total = describe(rows)
    total["macro_accuracy"] = math.fsum(
        r["rule_correct"] / r["questions"] for r in tasks.values()
    ) / len(tasks)
    if total["questions"] != sum(r["questions"] for r in groups):
        raise ValueError("Missing task")
    return dict(total=total, tasks=tasks, groups=groups, outputs=fingerprint(rows))


def run(a):
    meta = json.loads(META.read_bytes())
    data = Snapshot(a.root, sha256=meta["snapshot"])
    frequencies = priors(data)
    val = summary(grade(data, "validation", frequencies["counts"]))
    records, _, _, receipt = scores.inputs(data, a.predictions)
    test = summary(grade(data, "test", frequencies["counts"], {x["id"]: x for x in records}))
    if (
        val["total"]["questions"] != 1652
        or test["total"]["questions"] != 2502
        or any(
            receipt["results"][name]["predictions_sha256"] != meta["predictions"][name]
            or any(
                r[name + "_correct"] != meta["tasks"][t][name + "_correct"]
                for t, r in test["tasks"].items()
            )
            for name in scores.POLICIES
        )
    ):
        raise ValueError("Inconsistent public exam or checkpoint counts")
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_json(a.out / PRIORS, frequencies)
    with (a.out / TABLE).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(test["groups"][0]), lineterminator="\n")
        w.writeheader()
        w.writerows(test["groups"])
    result = dict(
        scores=digest(META),
        priors=digest(a.out / PRIORS),
        script=digest(Path(science_rules.__file__)),
        csv_sha256=digest(a.out / TABLE),
        validation=val,
        test=test,
    )
    atomic_json(a.out / SUMMARY, result)
    print(test["total"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--predictions", type=Path, default=Path("runs/continuation/gpt-oss/test"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(k.resolve()) for k in (a.root, a.predictions)):
        p.error("Choose a separate report directory")
    run(a)
