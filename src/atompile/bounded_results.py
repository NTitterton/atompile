"""Score a frozen transfer ballot. Use wheels as the unit of the main comparison."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from . import bounded_choices as choices

b = choices.b
t = choices.t
N = b.PER * len(b.FAMILIES)
M = b.MOVES
TARGET = 2000
MAIN = "bounded-league"
KINDS = choices.KINDS
ROLES = t.ARMS[:3]
GROUPS = tuple(f"{k}-{r}" for k in KINDS for r in ROLES)


def reward(g):
    if type(g) is not int or not t.FAILED <= g < t.MAX:
        raise ValueError("Expected integer gain")
    return Fraction(-1) if g == t.FAILED else Fraction(g, TARGET + abs(g))


def contrast(base, chosen):
    """The three-seed mean against a fixed choice. Keep exact zero ties."""
    if len(chosen) != 3:
        raise ValueError("Need three training seeds")
    differences = [reward(v) - reward(base) for v in chosen]
    value = sum(differences) / 3
    return dict(
        delta=float(value),
        better=bool(value > 0),
        worse=bool(value < 0),
        seed_deltas=[float(v) for v in differences],
    )


def events(g):
    z = np.asarray(g)
    if (
        z.ndim != 2
        or z.dtype.kind != "i"
        or not z.size
        or np.any(z < t.FAILED)
        or np.any(z >= t.MAX)
    ):
        raise ValueError("Expected nonempty integer responses")
    return dict(
        wheels=len(z),
        selections=z.size,
        reward=float(t.bounded(z).mean()),
        positive=int((z > 0).sum()),
        passes=int((z >= TARGET).sum()),
        missed=int((z < TARGET).sum()),
        unresolved=int((z == t.FAILED).sum()),
        pass_rate=float((z >= TARGET).mean()),
    )


def paired(first, second, worst):
    """Left minus right at identical seeds. Singleton rules broadcast over the seeds."""
    x, y = np.broadcast_arrays(first, second)
    if x.shape != y.shape or x.ndim != 2 or len(x) != len(worst):
        raise ValueError("Wrong comparison dimensions")
    u, v = (np.take_along_axis(worst, q, axis=1) for q in (x, y))
    return dict(
        observations=x.size,
        changed=int((x != y).sum()),
        up=int((u > v).sum()),
        down=int((u < v).sum()),
        same=int((u == v).sum()),
        gained=int(((u >= TARGET) & (v < TARGET)).sum()),
        lost=int(((u < TARGET) & (v >= TARGET)).sum()),
        mean_change=float((t.bounded(u) - t.bounded(v)).mean()),
    )


def main_effect(weak, prior, league):
    if (
        weak.shape != (len(prior), M)
        or prior.shape != (len(weak), 1)
        or league.shape != (len(weak), 3)
        or len(weak) == 0
    ):
        raise ValueError("Misaligned drawings")
    start = np.take_along_axis(weak, prior, axis=1).ravel().tolist()
    after = np.take_along_axis(weak, league, axis=1).tolist()
    changes = [contrast(x, y) for x, y in zip(start, after, strict=True)]
    mean = math.fsum(v["delta"] for v in changes) / len(changes)
    seeds = {
        str(s): math.fsum(v["seed_deltas"][i] for v in changes) / len(changes)
        for i, s in enumerate(b.SEEDS)
    }
    if not math.isclose(mean, math.fsum(seeds.values()) / 3, abs_tol=1e-14):
        raise ValueError("Inconsistent averages")
    up = sum(v["better"] for v in changes)
    down = sum(v["worse"] for v in changes)
    return dict(
        drawings=len(changes),
        mean=mean,
        seeds=seeds,
        improved=up,
        tied=len(changes) - up - down,
        worse=down,
    ), changes


def strategies(receipt, way, weak):
    ballot = receipt["answers"][way]["designers"]
    t.check_group(ballot, choices.DESIGNERS, [M] * N)
    t.check_group({"estimate": receipt["estimate"]}, ["estimate"], [M] * N)
    singles = {
        **ballot,
        "estimate": receipt["estimate"],
        "first": [0] * N,
        "best": weak.argmax(1).tolist(),
    }
    selected = {k: np.array(v, dtype=np.int64)[:, None] for k, v in singles.items()}
    selected["uniform"] = np.broadcast_to(np.arange(M), (N, M))
    for k in GROUPS:
        selected[k] = np.column_stack([selected[f"{k}-{s}"] for s in b.SEEDS])
    return selected


def grade(weak, moves):
    results = {k: events(np.take_along_axis(weak, index, axis=1)) for k, index in moves.items()}
    pairs = [(k, "prior") for k in GROUPS] + [(k, "estimate") for k in ("prior", MAIN)]
    for role in ROLES:
        pairs.extend(
            (f"{a}-{role}", f"{c}-{role}")
            for a, c in (("bounded", "post"), ("post", "guided"), ("bounded", "guided"))
        )
    for kind in KINDS:
        pairs.extend((f"{kind}-league", f"{kind}-{r}") for r in ("supervised", "direct"))
    comparisons = {f"{x}_vs_{y}": paired(moves[x], moves[y], weak) for x, y in pairs}
    effect, individual = main_effect(weak, moves["prior"], moves[MAIN])
    if not math.isclose(
        effect["mean"], comparisons["bounded-league_vs_prior"]["mean_change"], abs_tol=1e-14
    ):
        raise ValueError("Weighting error")
    return dict(
        limited_vs_prior=effect,
        offered=events(weak),
        none=int((weak.max(axis=1) < TARGET).sum()),
        no_improvement=int((weak.max(axis=1) <= 0).sum()),
        players=results,
        changes=comparisons,
    ), individual


def analyze(rows, gains, receipt):
    if (
        len(rows) != N
        or receipt["ids"] != [r["id"] for r in rows]
        or len(set(receipt["ids"])) != N
        or set(receipt["answers"]) != set(choices.WAYS)
        or any(
            not r["id"].startswith(b.FAMILIES[i // b.PER] + ".") or len(r["pairs"]) != M
            for i, r in enumerate(rows)
        )
        or receipt["estimate"] != [choices.estimate(row) for row in rows]
    ):
        raise ValueError("Changed physical menu, order or comparison")
    data = np.asarray(gains)
    if data.shape != (N, M, 16):
        raise ValueError("Missing loads or drawings")
    table = np.stack([t.validate(m, M) for m in data])
    large = b.large(rows)
    exceptional = np.array([r["id"] in large["over"] for r in rows])
    groups = {"all": np.arange(N)}
    for i, family in enumerate(b.FAMILIES):
        groups[family] = np.arange(i * b.PER, (i + 1) * b.PER)
    for name, take in (("extended", exceptional), ("original_range", ~exceptional)):
        if take.any():
            groups[name] = np.flatnonzero(take)
    report = {}
    details = {}
    for label, start in (("original", 0), ("shifted", 8)):
        weak = table[:, :, start : start + 8].min(axis=2)
        report[label] = {}
        details[label] = dict(weakest_ppm=weak.tolist(), decisions={})
        for way in choices.WAYS:
            moves = strategies(receipt, way, weak)
            summary = {}
            for group, index in groups.items():
                score, deltas = grade(weak[index], {k: v[index] for k, v in moves.items()})
                summary[group] = score
                if group == "all":
                    details[label]["decisions"][way] = dict(
                        changes=deltas,
                        positions={
                            k: x[:, 0].tolist() for k, x in moves.items() if x.shape[1] == 1
                        },
                    )
            report[label][way] = summary
    primary = report["original"]["unshared"]["all"]["limited_vs_prior"]
    return dict(
        primary=primary,
        large=large,
        groups={k: v.tolist() for k, v in groups.items()},
        results=report,
    ), dict(ids=receipt["ids"], **details)
