"""Grade complete Eight Moves paths with every initial wheel in the divisor."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from . import eight_fields as f
from .fetch import digest

e, d, score = f.e, f.d, f.score
COARSE = score.N * score.S
JOINT = 2 * COARSE
ENGINEERING = ("league", "local")
OTHER = tuple(k for k in e.JOINT if k != "league")


def sample():
    """Each of 15 partitions contributes exactly eight paired draws to each mean."""
    rng = np.random.default_rng(e.RESAMPLE)
    offsets = np.arange(e.FACTORS, dtype=np.int64) * e.MOVES
    picks = rng.integers(0, e.MOVES, size=(e.DRAWS, e.FACTORS, e.MOVES), dtype=np.int64)
    return (picks + offsets[None, :, None]).reshape(e.DRAWS, e.N)


def digits(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def measure(mode, rows):
    return {w: f.quality(mode, v) for w, v in rows.items()}


def frames(frame, invalid, old, values, mode, original, previous):
    if len(frame) != e.N or len(original) != e.N or len(previous) != e.N:
        raise ValueError("Use one record per starting rim")
    counts = Counter(frame)
    n = e.N
    ratings = [f.quality(mode, None) if w in invalid else values[w] for w in frame]
    total = sum(x["credit"] for x in ratings)
    robust = sum(x["robust"] for x in ratings)
    return dict(
        drawings=n,
        distinct=len(counts),
        rotations=len({e.cycle(w) for w in counts}),
        repeated=n - len(counts),
        most_common=max(counts.values()),
        historical=sum(w in old for w in frame),
        invalid=sum(w in invalid for w in frame),
        credit=total,
        score=total / (n * (COARSE if mode == "coarse" else JOINT)),
        robust=robust,
        coverage=robust / (n * score.N),
        uniform=counts[d.REFERENCE],
        unchanged=sum(w == x for w, x in zip(frame, original, strict=True)),
        teeth=sum(digits(w, x) for w, x in zip(frame, original, strict=True)),
        changes=sum(digits(w, x) for w, x in zip(frame, previous, strict=True)),
        idle=sum(w == x for w, x in zip(frame, previous, strict=True)),
    )


def strengths(mode, word, items, denied):
    if word not in denied:
        return items[word]
    if word in items:
        raise ValueError("Unexpected grade on unbalanced rim")
    return f.quality(mode, None)


def nominate(words, items, denied):
    if len(words) != e.N:
        raise ValueError("Exactly 120 terminal options required")
    ordered = sorted(
        set(words) - denied, key=lambda w: (-items[w]["robust"], -items[w]["credit"], w)
    )
    if not ordered:
        return None
    best = ordered[0]
    return dict(
        wheel=best,
        indices=[i for i, w in enumerate(words) if w == best],
        candidates=len(ordered),
        result=items[best],
    )


def amounts(rows, denied, frame):
    # Energies apply only to the 10/10 intersection for each individual drawing.
    totals = {k: [0, 0, 0] for k in f.PANELS["fine"]}
    for w in frame:
        if w in denied:
            continue
        a, b = (rows[w][k] for k in totals)
        mask = a.robust & b.robust
        for k, z in totals.items():
            record = score.common(rows[w][k], mask)
            if record is not None:
                for j, key in enumerate(("supply_u_eV", "work_u_eV", "uniform_u_eV")):
                    z[j] += record[key]
    return {
        k: dict(supply_u_eV=a, work_u_eV=b, uniform_u_eV=c, uniform_fraction=c / a if a else None)
        for k, (a, b, c) in totals.items()
    }


def distribution(left, right, picks):
    if len(left) != e.N or len(right) != e.N or picks.shape != (e.DRAWS, e.N):
        raise ValueError("Missing a pair or a resample")
    deltas = np.array(
        [x["credit"] - y["credit"] for x, y in zip(left, right, strict=True)], np.int64
    )
    denom = JOINT * e.N
    if int(np.max(np.abs(deltas))) > JOINT:
        raise ValueError("Impossible gain")
    sorted_totals = np.sort(deltas[picks].sum(1))
    lo, hi = map(int, sorted_totals[[499, 19500]])
    return dict(
        credit=int(deltas.sum()),
        gap=int(deltas.sum()) / denom,
        limits=[lo / denom, hi / denom],
        integer_limits=[lo, hi],
        draws=e.DRAWS,
        wins=int((deltas > 0).sum()),
        ties=int((deltas == 0).sum()),
        losses=int((deltas < 0).sum()),
        nonpositive=int((sorted_totals <= 0).sum()),
    )


def shared(left, right, rows, denied):
    """Partition the exact score difference by which launches both designs serve."""
    both = gain = loss = base = mine = added = removed = 0

    def series(word):
        if word in denied:
            return 0, np.zeros(score.N, np.int64)
        a, b = (rows[word][k] for k in f.PANELS["fine"])
        return a.robust & b.robust, a.rewards() + b.rewards()

    for x, y in zip(left, right, strict=True):
        a, xx = series(x)
        b, yy = series(y)
        common = a & b
        both += common.bit_count()
        base += int(yy[d.s.flags(common)].sum())
        mine += int(xx[d.s.flags(common)].sum())
        gain += (a & ~b).bit_count()
        loss += (b & ~a).bit_count()
        added += int(xx[d.s.flags(a & ~b)].sum())
        removed += int(yy[d.s.flags(b & ~a)].sum())
    return dict(
        both=both,
        neither=e.N * score.N - both - gain - loss,
        gain=gain,
        loss=loss,
        shared_mine=mine,
        shared_peer=base,
        gained_credit=added,
        lost_credit=removed,
        work_effect=mine - base,
        coverage_effect=added - removed,
    )


def sign(x):
    return int(x > 0) - int(x < 0)


def crossings(a, b, x, y):
    grid = [[0, 0, 0] for _ in range(3)]
    for c, d, u, v in zip(a, b, x, y, strict=True):
        grid[1 + sign(c["credit"] - d["credit"])][1 + sign(u["credit"] - v["credit"])] += 1
    return dict(
        coarse_rows_fine_columns=grid,
        strict_reversals=grid[0][2] + grid[2][0],
        changed=sum(sum(row) - row[i] for i, row in enumerate(grid)),
    )


def decision(primary, initial):
    return primary["credit"] > 0 and primary["integer_limits"][0] > 0 and initial["credit"] > 0


def matching(actions, frames):
    out = {}
    for player in OTHER:
        if player == e.INPUT:
            continue
        identical = []
        same_question = []
        for j, (xs, ys) in enumerate(zip(actions["league"], actions[player], strict=True)):
            left = frames["league"][j]
            right = frames[player][0 if player == "simultaneous" else j]
            same_question.append(
                sum(
                    d.pattern(w, e.order(i)[j]) == d.pattern(x, e.order(i)[j])
                    for i, (w, x) in enumerate(zip(left, right, strict=True))
                )
            )
            identical.append(sum(a == b for a, b in zip(xs, ys, strict=True)))
        out[player] = dict(
            same_decisions=identical,
            same_context=same_question,
            total=sum(identical),
            same_terminal=sum(
                x == y for x, y in zip(frames["league"][-1], frames[player][-1], strict=True)
            ),
        )
    return out


def grade(answers, original, layout, rows):
    steps = answers["frames"]
    if steps != e.paths(original, answers["actions"]):
        raise ValueError("Changed decision paths")
    denied = set(layout["coarse"]["invalid"])
    old = set(layout["coarse"]["historical"])
    for mode in f.PANELS:
        kept = f.verify_layout(mode, answers, original, layout[mode])
        pool = set(f.requested(steps, original, mode))
        if (
            sorted(rows[mode]) != kept
            or sorted(denied & pool) != layout[mode]["invalid"]
            or sorted(old & pool) != layout[mode]["historical"]
        ):
            raise ValueError("Inconsistent valid, observed or historical wheels")
    values = {mode: measure(mode, data) for mode, data in rows.items()}
    path = {
        player: [
            frames(y, denied, old, values["coarse"], "coarse", original, path[max(0, j - 1)])
            for j, y in enumerate(path)
        ]
        for player, path in steps.items()
    }
    last = {e.INPUT: original, **{k: steps[k][-1] for k in e.PLAYERS}}
    report = {}
    scores = {mode: {} for mode in values}
    for player, frame in last.items():
        metrics = frames(frame, denied, old, values["fine"], "fine", original, original)
        report[player] = dict(
            **metrics, mass_mDa=d.loads.MASS, energy=amounts(rows["fine"], denied, frame)
        )
        for mode in values:
            scores[mode][player] = [strengths(mode, w, values[mode], denied) for w in frame]
    picks = sample()
    comparisons = {}
    for player in OTHER:
        league, peer = scores["fine"]["league"], scores["fine"][player]
        coarse = scores["coarse"]
        details = distribution(league, peer, picks)
        share = shared(last["league"], last[player], rows["fine"], denied)
        if (
            share["work_effect"] + share["coverage_effect"] != details["credit"]
            or report["league"]["robust"] - report[player]["robust"]
            != share["gain"] - share["loss"]
        ):
            raise ValueError("Different credit or coverage difference")
        comparisons[player] = dict(
            **details,
            shared=share,
            refinement=crossings(coarse["league"], coarse[player], league, peer),
        )
    nominations = {p: nominate(last[p], values["fine"], denied) for p in ENGINEERING}
    return dict(
        coarse=path,
        terminal=report,
        individual=scores,
        direction="league minus named method",
        contrasts=comparisons,
        success=decision(comparisons["local"], comparisons[e.INPUT]),
        agreement=matching(answers["actions"], steps),
        nominations=nominations,
        direct=sorted({n["wheel"] for n in nominations.values() if n is not None}),
        resample=dict(
            seed=e.RESAMPLE,
            draws=e.DRAWS,
            ranks=[500, 19501],
            sha256_i64le=hashlib.sha256(picks.astype("<i8").tobytes()).hexdigest(),
        ),
        calls={
            mode: dict(
                positions=plan["requests"],
                unique=plan["simulated"],
                launches=score.N * score.WIDTH * len(f.PANELS[mode]) * plan["simulated"],
                orders=2,
            )
            for mode, plan in layout.items()
        },
    )


def build(picks, coarse, fine):
    answers, original = f.votes.locked(picks)
    layout, rows = {}, {}
    for k, pin in (("coarse", coarse), ("fine", fine)):
        report, rows[k] = f.read(k, pin, picks, answers, original)
        layout[k] = report["layout"]
    results = grade(answers, original, layout, rows)
    return dict(
        version="eight-results-1",
        protocol=e.PIN,
        choices=picks,
        coarse_report=coarse,
        fine_report=fine,
        source=digest(Path(__file__)),
        model_questions=answers["questions"],
        distinct_questions=answers["unique_model_prompts"],
        decisions=answers["decisions"],
        **results,
    )


def locked(pin, *, deep=False):
    doc = d.read(e.RESULTS, pin)
    if (
        doc["version"] != "eight-results-1"
        or doc["source"] != digest(Path(__file__))
        or doc["protocol"] != e.PIN
        or digest(e.ANSWERS) != doc["choices"]
        or digest(e.COARSE) != doc["coarse_report"]
        or digest(e.FINE) != doc["fine_report"]
        or doc["success"] != decision(doc["contrasts"]["local"], doc["contrasts"][e.INPUT])
    ):
        raise ValueError("Wrong endpoints or results")
    if deep and d.encode(
        build(doc["choices"], doc["coarse_report"], doc["fine_report"])
    ) != d.encode(doc):
        raise ValueError("Changed contrasts or selection")
    return doc
