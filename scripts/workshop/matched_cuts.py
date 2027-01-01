"""Reproduce the registered swap analysis after the original five-load score is public."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import brake_results as game
from atompile.fetch import digest
from examples.benchmark import matched_cuts as match

d, p = game.d, game.p
CFG = Path("configs/matched-cuts.json")
PIN = "23d96d6d68bf53d32f0527417f31a7066ebc47daf820009851b6a72c07f7b621"
OUT = Path("reports/matched-cuts.json")
RAW = d.archive(OUT)


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Different assignment protocol")
    cfg = json.loads(CFG.read_bytes())
    for name, stamp in cfg["sources"].items():
        if Path(name).is_symlink() or digest(Path(name)) != stamp:
            raise ValueError("Changed source " + name)
    if (
        cfg["groups"] != len(d.PAIRS)
        or cfg["questions"] != p.TEST
        or cfg["size"] != 4
        or cfg["answers"] != len(d.ACTIONS)
        or cfg["draws"] != match.DRAWS
        or cfg["seed"] != match.SEED
        or cfg["quantiles"] != [499, 19499]
        or cfg["split"] != "test"
        or cfg["player"] != "league"
        or match.game.CODES != d.ACTIONS
        or match.game.UNIT != game.UNIT
        or match.game.OPENING != p.DIVISOR
    ):
        raise ValueError("Unexpected player or assignments")
    return cfg


def recount(raw, sites, decisions, rewards, unit):
    """Verify every donor and target. Total the 12 nonidentity assignments by columns."""
    ids = np.asarray(sites, np.int64)
    actions = np.asarray(decisions, np.int64)
    matrix = rewards[ids[:, :, None], actions[ids][:, None, :]]
    if (
        matrix.shape != (120, 4, 4)
        or matrix.dtype != np.int64
        or not np.array_equal(matrix, np.array([x[1] for x in raw]))
        or not np.array_equal(actions[ids], np.array([x[0] for x in raw]))
    ):
        raise ValueError("Changed drafts or answers in assignment matrices")
    keep = np.diagonal(matrix, axis1=1, axis2=2)
    diagonal = keep.sum(1)
    outside = matrix.sum((1, 2)) - diagonal
    gap = 3 * diagonal - outside
    trials = keep[:, :, None] - matrix
    a = actions[ids]
    own = int(diagonal.sum())
    other = int(outside.sum())
    scale = 480 if unit == 128 else 480 * unit
    return dict(
        original=own,
        alternatives=other,
        own=own / scale,
        other=other / (3 * scale),
        difference=int(gap.sum()) / (3 * scale),
        numerator=int(gap.sum()),
        denominator=3 * scale,
        wins=int((trials > 0).sum()),
        losses=int((trials < 0).sum()),
        ties=int((trials == 0).sum()) - 480,
        different=int((a[:, :, None] != a[:, None, :]).sum()),
        varied_pairs=int((a != a[:, 0:1]).any(1).sum()),
        higher=int((gap > 0).sum()),
        lower=int((gap < 0).sum()),
        equal=int((gap == 0).sum()),
    )


def reference(raw, backwards):
    """Sum the random assignments in another order without a table of permutation totals."""
    ids = np.frombuffer(b"".join(match.random_orders()), np.uint8).reshape(match.DRAWS, 120)
    labels = np.asarray(match.ORDERS, np.int64)
    payments = np.asarray([a[1] for a in raw], np.int64)
    total = np.zeros(match.DRAWS, np.int64)
    for i in reversed(range(120)) if backwards else range(120):
        for j in range(4):
            total += payments[i, j, labels[ids[:, i], j]]
    observed = np.trace(payments, axis1=1, axis2=2).sum()
    denominator = 480 * game.UNIT
    values = np.sort(total)
    return dict(
        draws=match.DRAWS,
        seed=match.SEED,
        sha256=hashlib.sha256(total.astype("<i8").tobytes()).hexdigest(),
        below=int((total < observed).sum()),
        same=int((total == observed).sum()),
        above=int((total > observed).sum()),
        interval=[int(values[i]) / denominator for i in (499, 19499)],
        mean=int(payments.sum()) / (4 * denominator),
    )


def panel(drafts, table, coverage, votes, inspectors, score, backwards=False):
    sites = match.blocks(drafts)
    expected = [[i for i, v in enumerate(drafts) if d.holes(v) == pair] for pair in d.PAIRS]
    if (
        sites != expected
        or len(votes) != 17
        or len(inspectors) != 12
        or not set(p.STAGES) <= set(inspectors)
        or table.shape != (480, 16, 16)
        or coverage.shape != (480, 16)
        or table.dtype != np.int64
        or coverage.dtype != np.int64
    ):
        raise ValueError("Different panel or roles")
    indices = game.assignments(votes, 480)
    reward = table.sum(2)
    regret = table.max(1) - table[np.arange(480), indices["league"]]
    report, archive = {}, dict(sites=sites)
    methods = [
        ("design", indices, reward, game.UNIT),
        ("starts", indices, coverage, 128),
        ("inspection", inspectors, regret, p.DIVISOR),
    ]
    for role, members, points, unit in methods:
        out = report[role] = {}
        log = archive[role] = {}
        pay = points.tolist()
        for key in sorted(members, reverse=backwards):
            labels = list(map(int, members[key])) if role != "inspection" else members[key]
            item, raw = match.comparisons(labels, pay, sites, unit)
            if item != recount(raw, sites, labels, points, unit):
                raise ValueError("Independent assignment check failed")
            if role == "inspection":
                original = score["inspectors"]["league"]["policies"][key]["total"]
            else:
                original = score["actors"][key]["credit" if role == "design" else "robust"]
                if key in ("constant", "zero", "position") and (
                    item["varied_pairs"] or item["numerator"]
                ):
                    raise ValueError("A location-only control changed within a group")
            if original != item["original"]:
                raise ValueError("Different score from the original benchmark")
            out[key] = item
            log[key] = raw
    primary = archive["design"]["league"]
    dist = match.shuffled(primary)
    if reference(primary, backwards) != dist:
        raise ValueError("Different assignment distribution")
    report["shuffled"] = dist
    return report, archive


def evaluate(pin, backwards):
    cfg = settings()
    results = d.read(p.RESULTS, pin)
    plan, players = results["challenges"], results["votes"]
    if (
        results["design"] != cfg["sources"][str(d.PLAN)]
        or results["rules"] != p.PIN
        or results["protocol"] != d.PIN
        or results["scoring"] != digest(Path(game.__file__))
        or results["reader"] != game.play.source()
    ):
        raise ValueError("Inconsistent five-brake report")
    doc, drafts = game.play.verify(plan, players)
    questions = drafts["test"]
    measures = game.t.load_rows("test", doc["design"], results["test"], questions, players)
    table = game.t.matrix(questions, measures)
    coverage = np.asarray(
        [[measures[w].robust.bit_count() for w in d.choices(q)] for q in questions], np.int64
    )
    reference_score = game.panel("test", questions, measures, doc)
    if reference_score != results["panels"]["test"]:
        raise ValueError("The original physical grades could not be reproduced")
    scored, raw = panel(
        questions,
        table,
        coverage,
        doc["votes"]["test"],
        doc["challenges"]["test"],
        reference_score,
        backwards,
    )
    stream = d.encode(raw)
    return d.encode(
        dict(
            version=cfg["version"],
            protocol=PIN,
            grades=pin,
            player=players,
            report=digest(Path(__file__)),
            comparison=digest(Path(match.__file__)),
            archive=hashlib.sha256(stream).hexdigest(),
            **scored,
        )
    ), stream


def main():
    p0 = argparse.ArgumentParser(description=__doc__)
    p0.add_argument("mode", choices=("record", "verify"))
    p0.add_argument("--grades", required=True)
    args = p0.parse_args()
    fresh = args.mode == "record"
    if any(q.is_symlink() or q.exists() == fresh for q in (OUT, RAW)):
        p0.error("Record to fresh paths or verify original files")
    report, raw = evaluate(args.grades, not fresh)
    if fresh:
        with RAW.open("xb") as stream:
            stream.write(gzip.compress(raw, mtime=0))
        with OUT.open("xb") as stream:
            stream.write(report)
    if (
        OUT.stat().st_size != len(report)
        or OUT.read_bytes() != report
        or RAW.stat().st_size > 2_000_000
    ):
        p0.error("Assignment report changed")
    with gzip.open(RAW, "rb") as stream:
        if stream.read(len(raw) + 1) != raw:
            p0.error("Different outcomes by site")
    print(hashlib.sha256(report).hexdigest(), json.loads(report)["design"]["league"])


if __name__ == "__main__":
    main()
