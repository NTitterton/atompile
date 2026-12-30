"""Separate initial-state changes from integration errors in the loaded trajectories."""

from __future__ import annotations

import math

from . import torque_reading as reading
from . import warm_rim as m

PROTOCOL = "090e8954026586818f3da32883dba9a95f6dbd552f484a8b6d06033979ce6e2d"
GEARS = ("stock", "lighter", "reinforced")
SEED = 62101
STEPS = {"half": 0.125, "quarter": 0.0625}
PAIRS = (("original", "half"), ("half", "quarter"), ("half", "reheated"), ("original", "reheated"))


def prepared(cases):
    index = {(v["job"]["gear"], v["job"]["step_fs"]): v for v in cases if v["job"]["seed"] == SEED}
    if (
        set(index) != {(gear, h) for gear in GEARS for h in (0.25, 0.125)}
        or sum(v["job"]["seed"] == SEED for v in cases) != 6
    ):
        raise ValueError("Need both published starts for each first seed")
    return index


def spec(gear, key):
    if gear not in GEARS or key not in STEPS:
        raise ValueError("Unknown gear or step")
    return dict(
        id=f"{gear}-{key}-{SEED}",
        gear=gear,
        stream=GEARS.index(gear),
        seed=SEED,
        step_fs=STEPS[key],
    )


def angle(v):
    z = v["samples"][0][0]
    return [m.MDEG * (r[0] - z) for r in v["samples"]]


def stamped(item):
    return item["start"], item["initial_state"], item["samples"][0]


def one(cfg, case, reference, info):
    if (cfg["sample_fs"], cfg["hold_fs"], cfg["read_after_fs"], cfg["loads_pN_nm"]) != (
        10,
        1500,
        1100,
        [0, 1000, -1000],
    ):
        raise ValueError("Unexpected measurement window")
    if case["job"] != info or set(case["arms"]) != set(m.BRANCHES):
        raise ValueError("Mismatched preparation or cycle")
    base = reference["arms"]["zero"]
    heat = reference["arms"]["heat"]
    if (
        heat["end"] != base["start"]
        or reference["job"]["gear"] != info["gear"]
        or heat["stop"] is not None
    ):
        raise ValueError("Missing preparation")
    arms = case["arms"]
    count = 0
    for label, load in zip(m.BRANCHES, cfg["loads_pN_nm"], strict=True):
        r = arms[label]
        count += m.parse(r, cfg, info, label, load)
        if stamped(r) != stamped(base):
            raise ValueError("Different initial coordinates, velocities or forces")
    return dict(
        job=info,
        steps=count,
        start=base["start"],
        initial_state=base["initial_state"],
        stops={k: v["stop"] for k, v in arms.items() if v["stop"] is not None},
        peak_imbalance_eV={k: v["samples"][-1][8] for k, v in arms.items()},
        scores=reading.one(arms, cfg),
        **m.diagnose(arms, cfg),
    )


def difference(first, second):
    return None if first is None or second is None else second - first


def compare(a, b, first, second):
    changed = {}
    for method in reading.METHODS:
        x = first["scores"][method]["choice"]
        y = second["scores"][method]["choice"]
        changed[method] = [k for k in reading.DIRECTIONS if x[k] != y[k]]
    delta = {}
    peaks = {}
    for name in m.BRANCHES:
        a0, b0 = a[name], b[name]
        delta[name] = difference(
            first["displacement_mdeg"][name], second["displacement_mdeg"][name]
        )
        peaks[name] = (
            None
            if a0["stop"] or b0["stop"]
            else max(abs(x - y) for x, y in zip(angle(a0), angle(b0), strict=True))
        )
    p, q = first["paired"], second["paired"]
    return dict(
        changes=changed,
        late_change_mdeg=delta,
        max_abs_angle_change_mdeg=peaks,
        half_change_mdeg=q["half_difference_mdeg"] - p["half_difference_mdeg"] if p and q else None,
    )


def report(cfg, previous, new, observers):
    earlier = prepared(previous)
    known = {row["id"]: row["scores"] for row in observers["rows"]}
    if set(new) != set(GEARS):
        raise ValueError("Need all three fixtures")
    studies = {}
    total = 0
    for gear in GEARS:
        if set(new[gear]) != set(STEPS):
            raise ValueError("Missing drive step")
        source = earlier[gear, 0.25]
        fine = earlier[gear, 0.125]
        if stamped(source["arms"]["zero"])[:2] == stamped(fine["arms"]["zero"])[:2]:
            raise ValueError("Unexpectedly identical thermal controls")
        cases = dict(original=source, **new[gear], reheated=fine)
        trials = {}
        for label, case in cases.items():
            old = label in ("original", "reheated")
            info = case["job"] if old else spec(gear, label)
            drives = {k: case["arms"][k] for k in m.BRANCHES} if old else case["arms"]
            result = one(
                cfg,
                dict(job=case["job"], arms=drives),
                fine if label == "reheated" else source,
                info,
            )
            if old and result["scores"] != known[info["id"]]:
                raise ValueError("Changed archived decisions")
            if not old:
                total += result["steps"]
            trials[label] = result
        effects = {
            a + "_" + b: compare(cases[a]["arms"], cases[b]["arms"], trials[a], trials[b])
            for a, b in PAIRS
        }
        for name in m.BRANCHES:
            left, right, overall = (
                effects[k]["late_change_mdeg"][name]
                for k in ("original_half", "half_reheated", "original_reheated")
            )
            if None not in (left, right, overall) and not math.isclose(
                left + right, overall, abs_tol=1e-10, rel_tol=1e-12
            ):
                raise ValueError("Changes do not add up")
        studies[gear] = dict(trials=trials, comparisons=effects)
    return dict(gears=studies, new_steps=total, drives=18)
