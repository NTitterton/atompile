"""Test whether a split wheel keeps the same signed starts after moving the shafts."""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path

from . import split_drive as nominal
from .fetch import digest

drive, light = nominal.drive, nominal.light
CONFIG = Path("configs/split-mount.json")
OUT = Path("reports/split-mount.json")
RAW = OUT.with_suffix(".json.gz")
PIN = "d355e34164cc611e460cd255f1b5d8dec82e5751edc5d8453cd055887a86bf7e"
CHILD, PARENT = WHEELS = ("split-e5fe5d9e31f1", "grown-032")
MASS = {CHILD: 121984124, PARENT: 121998151}
OLD = "chosen"
NEW = ("minus", "plus", "step")
FEEDBACK = (OLD, *NEW[:2])
PROFILES = (OLD, *NEW)
INDEX = {name: light.MOUNT for name in WHEELS}
STARTS = tuple(product(drive.POSITIONS, drive.DIRECTIONS))
TRACK = (1, "cold_forward")


def settings():
    cfg = light.read(CONFIG, PIN, 16384)
    if (
        list(WHEELS) != cfg["wheels"]
        or list(MASS.values()) != cfg["mass_mDa"]
        or list(NEW) != cfg["new"]
        or tuple(drive.PROFILES) != PROFILES
        or tuple(cfg["signs"]) != drive.DIRECTIONS
        or tuple(drive.STEPS) != ("5fs", "1.25fs")
        or len(STARTS) != 32
        or light.ARM != OLD
        or drive.base.TIME != 672
    ):
        raise ValueError("Unexpected order, drive or span")
    for path, token in cfg["sources"].items():
        file = Path(path)
        if file.is_symlink() or not file.is_file() or digest(file) != token:
            raise ValueError("Changed input " + path)
    for name, arm in product(WHEELS, PROFILES):
        if list(drive.location(name, arm, INDEX)) != cfg["profiles"][arm]:
            raise ValueError("Changed drive profile")
    return cfg


def schedule():
    return tuple(product(WHEELS, NEW, drive.POSITIONS, drive.STEPS))


def nominal_check(run):
    if (
        run["panel"]["selected"] != CHILD
        or set(run["panel"]["parents"]) != {PARENT}
        or run["panel"]["reference"] != PARENT
        or set(run["results"]) != {CHILD}
        or run["results"][CHILD]["mass_mDa"] != MASS[CHILD]
        or not run["success"]
        or run["results"][CHILD]["motion"]["passing"] != 32
        or run["reference_result"]["motion"]["misses"] != [[OLD, *TRACK]]
    ):
        raise ValueError("Different launch history")


def passed(steps):
    if set(steps) != set(drive.STEPS) or any(type(r["ok"]) is not bool for r in steps.values()):
        raise ValueError("Incomplete or ungraded launch pair")
    return all(r["ok"] for r in steps.values())


def across(pairs, steps=drive.STEPS):
    """Retain the launch identity. Counts at separate spacings cannot be added."""
    if pairs.keys() != {(arm, *key) for arm, key in product(PROFILES, STARTS)}:
        raise ValueError("Missing operating condition")
    if not steps or not set(steps) <= set(drive.STEPS):
        raise ValueError("Unknown integration grid")
    for item in pairs.values():
        passed(item)
    return [
        list(key)
        for key in STARTS
        if all(pairs[arm, *key][s]["ok"] for arm, s in product(FEEDBACK, steps))
    ]


def trace(pairs):
    return {
        arm: {
            step: {k: r[k] for k in ("ok", "work_eV", "first_failure", "rejected", "window_passes")}
            for step, r in pairs[arm, *TRACK].items()
        }
        for arm in PROFILES
    }


def by_arm(pairs, arms):
    return {(a, *key): pairs[a, *key] for a, key in product(arms, STARTS)}


def summarize(pairs, mass):
    complete = across(pairs)
    individual = {s: across(pairs, (s,)) for s in drive.STEPS}
    modes = {arm: drive.aggregate(by_arm(pairs, (arm,)), mass) for arm in PROFILES}
    if not all(len(complete) <= modes[a]["passing"] for a in FEEDBACK):
        raise ValueError("Inconsistent launch intersection")
    return dict(
        complete=complete,
        complete_by_step=individual,
        results=modes,
        pooled=drive.aggregate(by_arm(pairs, FEEDBACK), mass),
        position_1_forward=trace(pairs),
        feedback_vs_step=drive.pair_delta(
            {k: pairs[OLD, *k] for k in STARTS},
            {k: pairs["step", *k] for k in STARTS},
        ),
    )


def compare(pairs):
    if set(pairs) != set(WHEELS):
        raise ValueError("Unexpected or missing wheel")
    scores = {k: summarize(pairs[k], MASS[k]) for k in WHEELS}
    a, b = (scores[k] for k in WHEELS)
    delta = len(a["complete"]) - len(b["complete"])
    work = a["pooled"]["mean_eV_per_kDa"] - b["pooled"]["mean_eV_per_kDa"]
    if not math.isfinite(work):
        raise ValueError("Nonfinite credited work")
    common = [k for k in a["complete"] if k in b["complete"]]
    good = delta > 0
    return dict(
        scores=scores,
        decision=dict(
            primary=good,
            strict=good and len(a["complete"]) == len(STARTS) and work > 0,
            complete_change=delta,
            common=common,
            gained=[k for k in a["complete"] if k not in common],
            lost=[k for k in b["complete"] if k not in common],
            work_change_eV_per_kDa=work,
        ),
        differences={
            k: drive.pair_delta(by_arm(pairs[CHILD], arms), by_arm(pairs[PARENT], arms))
            for k, arms in [*((a, (a,)) for a in PROFILES), ("pooled", FEEDBACK)]
        },
    )
