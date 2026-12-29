"""Audit the same fixed drawings on matched angles and on a separate midpoint grid."""

from __future__ import annotations

import math

import numpy as np

from . import angular_resolution as q
from . import pattern_grids as g

c = q.cost


def checked(values, count, width):
    x = np.asarray(values)
    if x.shape != (count, width) or x.dtype.kind != "i":
        raise ValueError("Unexpected torque table")
    c.valid(x)
    return x.astype(np.int64, copy=False)


def summary(raw):
    c.valid(raw)
    good = raw >= -c.MAX
    total = raw.size
    n = int(good.sum())
    # Sums here can exceed the range of a signed 64-bit integer.
    loss = sum(int(k) ** 2 for k in raw[good])
    return dict(
        readings=total,
        misses=total - n,
        squared_ticks=loss,
        rms=math.sqrt(loss / n) / c.TICKS if n else None,
        peak=int(np.abs(raw[good].astype(np.int64)).max()) / c.TICKS if n else None,
        stops={name: int((raw == c.MIN + i).sum()) for i, name in enumerate(q.game.STOPS)},
    )


def change(left, right):
    """The first entry always represents the more permissive family."""
    keys = ("misses", "squared_ticks")
    if left["readings"] != right["readings"]:
        raise ValueError("The same number of angles is required")
    result = None
    if left["misses"] != right["misses"]:
        result = "indexed" if left["misses"] < right["misses"] else "uniform"
    elif left["misses"] < left["readings"]:
        first, second = [tuple(item[k] for k in keys) for item in (left, right)]
        result = "tied" if first == second else "indexed" if first < second else "uniform"
    return dict(
        lower_cost=result,
        miss_change=left["misses"] - right["misses"],
        squared_ticks_change=left["squared_ticks"] - right["squared_ticks"]
        if result is not None and left["misses"] == right["misses"]
        else None,
        rms_percent=100 * (left["rms"] / right["rms"] - 1)
        if not (left["misses"] or right["misses"]) and right["rms"]
        else None,
    )


def panel(raw):
    primary = raw[:, :2]
    loads = {str(v): summary(raw[:, k]) for k, v in enumerate(q.LEVELS)}
    pairs = {str(v): summary(raw[:, i : i + 2]) for i, v in enumerate(q.LEVELS) if not i % 2}
    if pairs["925"] != summary(primary):
        raise ValueError("Unexpected primary setting")
    return dict(paired=pairs, signed=loads)


def score(word, rows, original, earlier):
    q.game.read(word)
    if (
        set(original) != {"interpolated", "refined", "residual"}
        or type(original["residual"]) not in (int, float)
        or not 0 <= original["residual"] <= 1e-5
    ):
        raise ValueError("Incomplete direct measurement")
    interp = checked(original["interpolated"], q.SIZE, 2)
    refined = checked(original["refined"], 2 * q.SIZE, len(q.LEVELS))
    search = checked(q.at(rows, word), q.SIZE, 2)
    match = g.compare(search, interp)
    if (
        match["recovered"] + match["lost"] + match["new_stop_reason"]
        or (match["max_ticks"] or 0) > 1
    ):
        raise ValueError("Direct and local torque differ")
    control = None
    if earlier is not None:
        old = checked(earlier, 16 * 64, 2)
        control = g.compare(old, refined[::8, :2])
        if control["changed"]:
            raise ValueError("Earlier 64-angle values changed")
    grids = {}
    for step in q.PER_PITCH:
        jump = q.FINE // step
        before = interp[::jump]
        after = refined[:: 2 * jump, :2]
        grids[str(step)] = dict(
            search=summary(search[::jump]),
            direct=summary(before),
            refined=summary(after),
            variation=g.compare(before, after),
        )
    return dict(
        agreement=match,
        earlier=control,
        residual=original["residual"],
        grids=grids,
        even=panel(refined[::2]),
        odd=panel(refined[1::2]),
        combined=panel(refined),
    )


def versus(items, indexed, uniform):
    first, second = items[indexed], items[uniform]
    out = dict(
        indexed=indexed,
        uniform=uniform,
        different=sum(a != b for a, b in zip(indexed, uniform, strict=True)),
    )
    for key in ("even", "odd", "combined"):
        out[key] = {
            group: {load: change(v, second[key][group][load]) for load, v in inputs.items()}
            for group, inputs in first[key].items()
        }
    return out


def analysis(picks, library, record, earlier):
    roles = q.assignments(picks["search"])
    if (
        roles != picks["roles"]
        or set(record) != set(roles.values())
        or set(earlier) != set(q.game.NOMINAL.values())
    ):
        raise ValueError("Missing submitted or reference gear")
    results = {w: score(w, library, record[w], earlier.get(w)) for w in sorted(record)}
    pairs = {
        "original": versus(results, *[roles[k] for k in ("nominal-indexed", "nominal-uniform")])
    }
    for key in q.PER_PITCH:
        pairs[str(key)] = versus(results, roles[f"s{key}-p16"], roles[f"s{key}-p1"])
        for period in q.ring.PERIODS:
            if f"s{key}-p{period}" not in roles:
                continue
            word = roles[f"s{key}-p{period}"]
            entry = picks["search"][str(key)][str(period)]
            actual = results[word]["grids"][str(key)]["search"]
            if any(entry[k] != actual[k] for k in ("misses", "squared_ticks")):
                raise ValueError("Different search score after restoring the submitted code")
    primary = pairs[str(q.FINE)]["odd"]["paired"]["925"]
    return dict(
        primary=primary,
        pairs=pairs,
        by_design=results,
        roles=roles,
        drawings=len(results),
        checked=sum(v["agreement"]["total"] for v in results.values()),
        differing=sum(v["agreement"]["changed"] for v in results.values()),
        prior_count=sum((v["earlier"] or {}).get("total", 0) for v in results.values()),
    )
