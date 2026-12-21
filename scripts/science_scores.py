"""Rescore the three frozen checkpoints per task and source using aligned test labels."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

from atompile import bench, exam
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from atompile.tasks import Example, split_for

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "reports"
POLICIES = bench.POLICIES
NAMES = bench.NAMES
HOLDOUT = "continuation_science"


def inputs(data, folder):
    models, report = bench.policies(folder)
    if digest(folder / "result.json") != digest(PROJECT / "placement.json") or data.files[
        f"data/{HOLDOUT}/test/test.parquet"
    ]["sha256"] not in {r["recipe"]["input_sha256"] for r in report["test_files"]}:
        raise ValueError("Unexpected questions or model report")
    labels = {row["id"]: key for row, key in exam._labels(data, "test")}
    used = set()
    groups = set()
    fit = Counter()
    counts = defaultdict(Counter)
    menus = {}
    for r in exam._rows(data, HOLDOUT, "train"):
        x = Example.read(r)
        if (
            x.id in used
            or split_for(x.group) != "train"
            or x.task not in NAMES
            or x.actions != menus.setdefault(x.task, x.actions)
        ):
            raise ValueError("Unexpected training question")
        fit[x.source, x.task] += 1
        counts[x.task][x.answer] += 1
        used.add(x.id)
        groups.add(x.group)
    base = {task: max(menus[task], key=freq.__getitem__) for task, freq in counts.items()}
    result = []
    for r in exam._rows(data, HOLDOUT, "test"):
        x = Example.read(r)
        key = labels.pop(x.id)
        if (
            x.id in used
            or x.group in groups
            or split_for(x.group) != "test"
            or x.actions != menus[x.task]
            or key["group"] != x.group
            or key["answer"] not in x.actions
        ):
            raise ValueError("Inconsistent science split or menu")
        item = dict(
            id=x.id,
            group=x.group,
            task=x.task,
            source=x.source,
            answer=key["answer"],
            raw=x.answer,
            frequent=base[x.task],
            menu=x.actions,
        )
        used.add(x.id)
        for name, lookup in models.items():
            pred = lookup.pop(x.id)
            move = pred["moves"][0]
            prob = pred["probabilities"][0]
            if (
                any(pred[k] != r[k] for k in ("answer", "group", "task"))
                or move not in x.actions
                or not 0 <= prob <= 1
                or prob < max(pred["probabilities"])
                or len(set(pred["moves"])) != len(pred["moves"])
                or not set(pred["moves"]).issubset(x.actions)
            ):
                raise ValueError("Inconsistent prediction or option")
            item[name] = move
            item[name + "_probability"] = prob
        result.append(item)
    if len(result) != 2502 or sum(fit.values()) != 25001 or labels or any(models.values()):
        raise ValueError("Incomplete paired scores")
    return result, fit, dict(counts), report


def expected(keys, choices):
    """Expected matches if the observed top predictions are shuffled in this group."""
    if not keys or len(keys) != len(choices):
        raise ValueError("Missing paired predictions")
    freq = Counter(keys)
    return sum(freq[k] for k in choices) / len(keys)


def metrics(items):
    if not items or len({x["task"] for x in items}) != 1:
        raise ValueError("Work within one task")
    menu = items[0]["menu"]
    freq = items[0]["frequent"]
    if any(r["menu"] != menu or r["frequent"] != freq for r in items):
        raise ValueError("Inconsistent baseline")
    gold = [x["answer"] for x in items]
    row = dict(
        test=len(items),
        compositions=len({x["group"] for x in items}),
        choices=len(menu),
        corrected=sum(x["raw"] != x["answer"] for x in items),
        uniform_expected=len(items) / len(menu),
        frequent=freq,
        frequent_correct=gold.count(freq),
    )
    for name in POLICIES:
        answers = [x[name] for x in items]
        row[name + "_correct"] = sum(a == b for a, b in zip(gold, answers, strict=True))
        row[name + "_raw_correct"] = sum(x["raw"] == x[name] for x in items)
        row[name + "_choices"] = len(set(answers))
        row[name + "_confidence"] = math.fsum(x[name + "_probability"] for x in items) / len(items)
        row[name + "_shuffled"] = expected(gold, answers)
    row["gained"] = sum(x["self_play"] == x["answer"] != x["supervised"] for x in items)
    row["lost"] = sum(x["supervised"] == x["answer"] != x["self_play"] for x in items)
    row["changed"] = sum(x["supervised"] != x["self_play"] for x in items)
    return row


def calculate(rows, fit, counts, report, families):
    cells = defaultdict(list)
    for r in rows:
        cells[r["source"], r["task"]].append(r)
    detail = [
        dict(source=s, family=families[s], task=t, continuation_train=fit[s, t], **metrics(items))
        for (s, t), items in sorted(cells.items())
    ]
    totals = {}
    for task in NAMES:
        items = [x for x in rows if x["task"] == task]
        d = metrics(items)
        pieces = [q for q in detail if q["task"] == task]
        d["sources"] = len(pieces)
        d["continuation_train"] = sum(counts[task].values())
        for name in POLICIES:
            m = report["results"][name]["tasks"][task]
            if m["count"] != len(items) or not math.isclose(
                m["accuracy"] * len(items), d[name + "_raw_correct"], abs_tol=1e-9
            ):
                raise ValueError("Incorrect unadjusted score")
            d[name + "_by_source_shuffled"] = math.fsum(e[name + "_shuffled"] for e in pieces)
        d["gold_histogram"] = dict(Counter(q["answer"] for q in items))
        d["self_play_histogram"] = dict(Counter(q["self_play"] for q in items))
        d["train_histogram"] = dict(counts[task])
        totals[task] = d
    sensitivity = bench.read(PROJECT / "force-sensitivity.json")["models"]
    headline = {}
    for key in (
        "uniform_expected",
        "frequent_correct",
        *(n + "_correct" for n in POLICIES),
        "self_play_by_source_shuffled",
    ):
        amount = math.fsum(item[key] for item in totals.values())
        headline[key] = dict(
            correct=amount,
            question_accuracy=amount / len(rows),
            equal_task_accuracy=math.fsum(item[key] / item["test"] for item in totals.values())
            / len(totals),
        )
    for name in POLICIES:
        reference = sensitivity[name]["eligible_original"]
        actual = headline[name + "_correct"]["equal_task_accuracy"]
        if (
            not math.isclose(actual, reference["science"], abs_tol=1e-12)
            or reference["correct"] != totals["force"][name + "_correct"]
        ):
            raise ValueError("Aligned checkpoint scores do not match")
    return detail, dict(
        questions=len(rows),
        compositions=len({x["group"] for x in rows}),
        test_sources=len({q["source"] for q in detail}),
        cells=len(detail),
        corrected=sum(q["corrected"] for q in detail),
        headline=headline,
        tasks=totals,
    )


def run(a):
    data = Snapshot(a.root, sha256=a.sha256)
    sources = PROJECT / "science-sources.csv"
    if (
        digest(sources) != bench.read(PROJECT / "science-sources.json")["csv_sha256"]
        or digest(sources) != data.files["provenance/science-sources.csv"]["sha256"]
    ):
        raise ValueError("Source catalog differs from the snapshot")
    with sources.open(newline="") as handle:
        families = {q["source"]: q["family"] for q in csv.DictReader(handle)}
    rows, fit, counts, report = inputs(data, a.predictions)
    detail, stats = calculate(rows, fit, counts, report, families)
    a.out.mkdir(parents=True, exist_ok=True)
    table = a.out / "science-scores.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detail[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(detail)
    out = dict(
        version="science-scores-v1",
        snapshot=data.sha256,
        placement=digest(PROJECT / "placement.json"),
        corrections=digest(PROJECT / "force-sensitivity.json"),
        sources=digest(sources),
        predictions={k: report["results"][k]["predictions_sha256"] for k in POLICIES},
        csv_sha256=digest(table),
        **stats,
    )
    atomic_json(a.out / "science-scores.json", out)
    print(
        out["cells"],
        "task-source cells",
        out["test_sources"],
        "sources",
        out["headline"]["self_play_correct"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--predictions", type=Path, default=Path("runs/continuation/gpt-oss/test"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args()
    if any(args.out.resolve().is_relative_to(k.resolve()) for k in (args.root, args.predictions)):
        p.error("Choose a separate reporting location")
    run(args)
