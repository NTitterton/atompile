"""Referee for one blind submission on five proposals and four full-cycle conditions."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter
from statistics import fmean

import numpy as np

from atompile import grade

from . import cycle_exam as exam
from .cycle_game import CASES, Competition, ProposalSet

FINE = "half_step"


def readings(raw, rows):
    """Reduce the larger motion ledger to exactly the proposals in the exported questions."""
    menus = {r["id"]: r for r in rows}
    cells = Counter()
    slots = {}
    measured = {}
    for q in rows:
        cell = q["mesh"], q["load_pn_nm"], q["pitch_ps"]
        slots[q["id"]] = cells[cell]
        cells[cell] += 1
        for code in ProposalSet.from_row(q).codes:
            measured[q["id"], code] = {}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        k, c = r["id"], r["code"]
        if k not in menus or menus[k]["mesh"] != r["mesh"] or int(r["slot"]) != slots[k]:
            raise ValueError("Unknown request or changed test stratum")
        role = [name for name in r["roles"].split() if name.startswith("v1.rank")]
        if (k, c) not in measured:
            if role:
                raise ValueError("Changed proposal list")
            continue
        options = [p["code"] for p in menus[k]["proposals"]]
        block = measured[k, c]
        label = r["condition"]
        if role != [f"v1.rank{options.index(c) + 1}"] or label in block:
            raise ValueError("Changed rank or repeated measurement")
        value = float(r["credited_delivery"])
        ok = grade._load(r["admissible"])
        accurate = grade._load(r["accurate"])
        failed = r["failures"].split()
        if (
            type(ok) is not bool
            or type(accurate) is not bool
            or ok == bool(failed)
            or (ok and (not accurate or r["status"] != "completed"))
            or not 0 <= value <= 1.01000001
            or (not ok and value != 0)
        ):
            raise ValueError("Inconsistent pass flag or credit")
        block[label] = dict(
            condition=label,
            status=r["status"],
            token=r["token"],
            accurate=accurate,
            admissible=ok,
            delivery=value,
            failed=failed,
        )
    for (k, _), block in measured.items():
        if tuple(block) != CASES + ((FINE,) if slots[k] == 0 else ()):
            raise ValueError("Incomplete or shuffled conditions")
    return measured


def episodes(rows, measured):
    """Attach only the four scored conditions, excluding every finer repeat."""
    for r in rows:
        options = []
        for p in r["proposals"]:
            block = measured[r["id"], p["code"]]
            options.append(dict(**p, trials=[block[c] for c in CASES]))
        yield dict(r, proposals=options)


def block(bundles):
    cases = [t for b in bundles for t in b]
    return dict(
        requests=len(bundles),
        attempts=len(cases),
        passed=sum(t["admissible"] for t in cases),
        all_passed=sum(all(t["admissible"] for t in b) for b in bundles),
        delivery=fmean(t["delivery"] for t in cases),
        worst_delivery=fmean(min(t["delivery"] for t in b) for b in bundles),
        status=dict(Counter(t["status"] for t in cases)),
        failures=dict(Counter(f for t in cases for f in t["failed"])),
    )


def summary(rows, measured, picks):
    data = [measured[q["id"], picks[q["id"]]] for q in rows]
    main = [[b[c] for c in CASES] for b in data]
    return dict(
        overall=block(main),
        by_gear={
            m: block([b for q, b in zip(rows, main, strict=True) if q["mesh"] == m])
            for m in sorted({q["mesh"] for q in rows})
        },
        by_condition={c: block([[b[c]] for b in data]) for c in CASES},
        fine_nominal=block([[b[FINE]] for b in data if FINE in b]),
        fine_flips=sum(
            b["nominal"]["admissible"] != b[FINE]["admissible"] for b in data if FINE in b
        ),
    )


def compare(rows, measured, left, right):
    """Positive differences favor the submission. Keep identical choices and ties."""
    game = Competition(episodes(rows, measured))
    changes = []
    rewards = []
    values = []
    if left.keys() != right.keys() or left.keys() != {r["id"] for r in rows}:
        raise ValueError("Expected one action per player on every request")
    for i, q in enumerate(game.requests):
        a, b = left[q.id], right[q.id]
        (r, _), (u, v) = game.match(i, q.codes.index(a), q.codes.index(b))
        changes.append(
            fmean(
                measured[q.id, a][c]["delivery"] - measured[q.id, b][c]["delivery"] for c in CASES
            )
        )
        rewards.append(r)
        values.append(u - v)
    draws = np.asarray(changes)[exam.draws(rows)].mean(axis=1)
    first, second = summary(rows, measured, left), summary(rows, measured, right)
    diff = first["overall"]["delivery"] - second["overall"]["delivery"]
    if not math.isclose(fmean(changes), diff, rel_tol=0, abs_tol=1e-14):
        raise ValueError("Unbalanced comparison")
    return dict(
        questions=exam.QUESTIONS,
        submission=first,
        opponent=second,
        paired=dict(
            difference=fmean(changes),
            percentiles=np.percentile(draws, [5, 95]).tolist(),
            changed=sum(left[k] != right[k] for k in left),
            better=sum(d > 0 for d in changes),
            tied=sum(d == 0 for d in changes),
            worse=sum(d < 0 for d in changes),
            mean_utility_difference=fmean(values),
            mean_duel_reward=fmean(rewards),
        ),
    )


def submitted(rows, candidate, against, source, pin):
    """Check the submissions, then open the test ledger once and grade both players."""
    a = exam.parse(candidate.read_bytes(), rows)
    b = exam.controls("first", rows) if against is None else exam.parse(against.read_bytes(), rows)
    groups = readings(exam._read(source, pin), rows)
    return dict(ledger=pin, **compare(rows, groups, a, b))


def table(result):
    """Show the principal work and reliability outcomes, with the paired uncertainty."""
    lines = ["Player        Delivery    Passes    All four    Worst trial"]
    for role in ("submission", "opponent"):
        values = result[role]["overall"]
        passed = f"{values['passed']}/{values['attempts']}"
        four = f"{values['all_passed']}/{values['requests']}"
        lines.append(
            f"{role.title():12s} {values['delivery']:9.2%} {passed:>9s} {four:>11s} {values['worst_delivery']:14.2%}"
        )
    paired = result["paired"]
    lo, hi = paired["percentiles"]
    lines.extend(
        [
            f"Paired delivery difference {paired['difference'] * 100:+.2f} percentage points "
            f"(90% interval {lo * 100:+.2f} to {hi * 100:+.2f})",
            f"Per request the submission delivered more on {paired['better']}, the same on "
            f"{paired['tied']} and less on {paired['worse']}.",
            f"Mean duel reward {paired['mean_duel_reward']:+.5f}",
        ]
    )
    return "\n".join(lines)
