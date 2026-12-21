"""Play the load scheduling game on calibration only, then lock a build using new starts."""

from __future__ import annotations

import argparse
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import reducer_match as match

from atompile.fetch import digest
from nanollm.gears import mount_game as game

TRIPLES = tuple(combinations(range(9), 3))


def payoffs(table):
    """Return a policy by adversary matrix, each adversary choosing three different starts."""
    v = np.asarray(table, dtype=np.float64)
    if (
        v.ndim != 2
        or not len(v)
        or v.shape[1] != 9
        or not np.isfinite(v).all()
        or v.min() < 0
        or v.max() > 1.01000001
    ):
        raise ValueError("Invalid calibration results")
    return 0.5 * (v.mean(axis=1, keepdims=True) + v[:, TRIPLES].mean(axis=2))


def build_table(cfg, phase, data, menu):
    """Only read the measured row for the gain that applies to the requested load."""
    if phase not in ("development", "validation"):
        raise ValueError("Final measurements cannot influence policy choice")
    (dt,) = cfg[phase]["dt_ps"]
    frames = match.frames(cfg, phase)
    records = match.index(data)
    table = []
    seen = {}
    for p in menu:
        values = []
        for i, t in frames.items():
            a = match.action(cfg, p, t)
            key = a, i
            if key not in seen:
                task = match.job(a, i, t, dt, cfg[phase]["pitches"])
                m = records[match.signed(task)]["run"]
                seen[key] = match.drive.value(m)
            values.append(seen[key])
        table.append(values)
    return table


def rank(values, count):
    if count < 1 or count > len(values) or any(not 0 <= x <= 1.01000001 for x in values):
        raise ValueError("Invalid challenge")
    ids = sorted(range(len(values)), key=values.__getitem__)[:count]
    mean = math.fsum(values) / len(values)
    tail = math.fsum(values[i] for i in ids) / count
    return dict(mean=mean, worst=ids, low=tail, score=0.5 * (mean + tail))


def solve(plan, menu, table):
    if len(menu) != len(table) or len(menu) < 3 or len(set(menu)) != len(menu):
        raise ValueError("Invalid policy menu")
    m = payoffs(table)
    p, q, curve = game.equilibrium(m, plan["rounds"], plan["rate"])
    value = game.exact(m)
    final = curve[-1]
    if not final["lower"] - 1e-7 <= value <= final["upper"] + 1e-7 or any(
        np.min(z) < 0 or not np.isclose(z.sum(), 1.0) for z in (p, q)
    ):
        raise ValueError("Inconsistent saddle point bounds")
    scores = [rank(values, 3) for values in table]
    if not np.allclose(m.min(axis=1), [x["score"] for x in scores], atol=1e-14, rtol=0):
        raise ValueError("Wrong challenge")
    pure = min(range(len(menu)), key=lambda j: (-scores[j]["score"], menu[j]))
    # Identical rows have exactly equal probabilities at every iteration by symmetry.
    # Remove floating-point differences between matrix kernels before resolving ties.
    groups = {}
    for i, row in enumerate(table):
        groups.setdefault(tuple(row), []).append(i)
    for ids in groups.values():
        p[ids] = math.fsum(p[ids]) / len(ids)
    order = sorted((i for i in range(len(menu)) if i != pure), key=lambda i: (-p[i], menu[i]))
    chosen = [pure, *order[:2]]
    entries = [
        dict(policy=list(menu[i]), **scores[i], probability=float(p[i]), deliveries=table[i])
        for i in chosen
    ]
    return [e["policy"] for e in entries], dict(
        policies=len(menu),
        unique_profiles=len(groups),
        challenger_triples=len(TRIPLES),
        exact=value,
        held_by_pure=scores[pure]["score"],
        curve=curve,
        shortlist=entries,
        designer=p.tolist(),
        challenger=q.tolist(),
    )


def compare(menu, table):
    """Select by the six worst outcomes and mean over 17 cases, including nominal."""
    if len(set(menu)) != 3 or len(menu) != 3 or any(len(row) != 17 for row in table):
        raise ValueError("Expected three candidates and seventeen starts")
    entries = [
        dict(policy=list(p), **rank(row, 6), deliveries=row)
        for p, row in zip(menu, table, strict=True)
    ]
    winner = min(entries, key=lambda z: (-z["score"], -z["mean"], z["policy"]))
    return [winner["policy"]], entries


def decision(cfg, root, phase):
    shortlist = phase == "shortlist"
    if not shortlist and phase != "selection":
        raise ValueError("Unknown decision phase")
    prev = "development" if shortlist else "validation"
    data = match.verified(cfg, prev, root)
    result = dict(
        protocol=digest(match.PLAN),
        phase=phase,
        input=digest(root / (prev + ".json")),
        choices={},
        detail={},
    )
    if not shortlist:
        first = root / "shortlist.json"
        result["shortlist"] = digest(first)
        training = match.read(first)
    for arm in match.ARMS:
        if shortlist:
            menu = list(match.policies(cfg, arm))
            selection, info = solve(cfg["training"], menu, build_table(cfg, prev, data, menu))
        else:
            menu = list(map(tuple, training["choices"][arm]))
            selection, info = compare(menu, build_table(cfg, prev, data, menu))
        result["choices"][arm] = selection
        result["detail"][arm] = info
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("shortlist", "selection"))
    p.add_argument("--root", type=Path, default=match.RUNS)
    args = p.parse_args()
    result = decision(match.setup(), args.root, args.phase)
    path = args.root / (args.phase + ".json")
    match.drive.store(path, result)
    print(args.phase, digest(path))
    for name in match.ARMS:
        print(name, result["choices"][name])
