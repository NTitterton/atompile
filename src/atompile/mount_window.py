"""Compare the same signed starts and relative offsets at three nominal shaft spacings."""

from __future__ import annotations

import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

from . import finer_mount as prior
from .fetch import digest

PIN = "acec01fa4f9f6c8284e11c89fc55d0a12ae58efdfa781b76ab29538730fead11"
CONFIG = Path("configs/mount-window.json")
OUT = Path("reports/mount-window.json")
RAW = OUT.with_suffix(".json.gz")
MANIFEST = prior.MANIFEST
STEPS = prior.STEPS
WHEELS = prior.WHEELS
CHILD, PARENT = WHEELS
STARTS = prior.STARTS
NEAR, MID, ORIGINAL = CENTERS = (80.25, 80.375, 80.50)
OFFSETS = (-0.25, -0.125, 0, 0.125, 0.25)
KNOWN = dict(zip(prior.SPANS, (80.25, 80.5, 80.75), strict=True))
NEW = (80.0, 80.125, 80.375, 80.625)
SPANS = tuple(sorted(set(KNOWN.values()) | set(NEW)))
TRIES = tuple(product(WHEELS, NEW, range(16), prior.DIRECTIONS, STEPS))
REFERENCE = tuple(product(WHEELS, KNOWN.values(), range(16), prior.DIRECTIONS, STEPS))
SETTINGS = {"all_three": STEPS, "last_two": STEPS[1:], **{k: (k,) for k in STEPS}}


def settings():
    if CONFIG.is_symlink() or digest(CONFIG) != PIN:
        raise ValueError("Changed tolerance window")
    cfg = json.loads(CONFIG.read_text())
    old = prior.settings()
    cases = len(TRIES) // len(STEPS)
    drive_steps = cases * sum(round(3 * 672 / dt) for dt in prior.DT.values())
    control_steps = cases * sum(round(84 / dt) for dt in prior.DT.values())
    if (
        cfg["version"] != "mount-window-1"
        or cfg["protocol"] != prior.PIN
        or cfg["earlier"] != old["parent_report"]
        or tuple(cfg["wheels"]) != WHEELS
        or cfg["manifest"] != MANIFEST
        or tuple(cfg["offsets_A"]) != OFFSETS
        or tuple(cfg["new_A"]) != NEW
        or tuple(cfg["known_A"]) != tuple(KNOWN.values())
        or (cfg["proposed_A"], cfg["other_A"], cfg["baseline_A"]) != CENTERS
        or {a + b for a, b in product(CENTERS, OFFSETS)} != set(SPANS)
        or tuple(v / 1000 for v in cfg["grid_fs"]) != tuple(prior.DT.values())
        or cfg["steps"] != drive_steps
        or cfg["controller_steps"] != control_steps
        or cfg["launches"] != len(TRIES)
        or cfg["reused"] != len(REFERENCE)
        or cfg["passes"] != 2
        or any(
            cfg[k] != old[k]
            for k in (
                "limits",
                "positions",
                "directions",
                "motor_pN_nm",
                "brake_pN_nm",
                "windows",
                "window_ps",
                "profile",
                "update_ps",
                "cutoff_ps",
                "axial_A",
            )
        )
    ):
        raise ValueError("Changed motors, spacings, offsets or exposure")
    return cfg


def template(case):
    """Every new placement uses the identities and clock of the original center."""
    name, span, j, direction, step = case
    if case not in TRIES or type(j) is not int or type(span) is not float:
        raise ValueError("Expected one scheduled drawing, spacing, start and grid")
    return name, "chosen", j, direction, "1.25fs" if step == prior.FINE else step


def setup(start, case):
    ref = template(case)
    span = case[1]
    if (
        (*prior.key(start), start["step"]) != ref
        or start["span_A"] != ORIGINAL
        or start["axial_A"] != -5.75
    ):
        raise ValueError("Expected the paired source launch at 80.5 angstrom")
    source = prior.source(start, case[-1])
    if source["span_angstrom"] != ORIGINAL or source["axial_angstrom"] != -5.75:
        raise ValueError("Different source spacing")
    return dict(source, span_angstrom=span)


def decode(start, case, launch):
    """Check the original template, then pass the moved mount to the interval validator."""
    src = setup(start, case)
    if (
        set(launch) != {"source_id", "settings", "release", "raw"}
        or launch["source_id"] != start["id"]
        or prior.encode(launch["settings"]) != prior.encode(src)
    ):
        raise ValueError("Unexpected drive settings or source id")
    release, row = launch["release"], launch["raw"]
    angle = prior.previous.shaft.seat(release)[0]
    if angle is None:
        if row is not None:
            raise ValueError("Unseated wheel cannot have a trajectory")
        return dict(
            ok=False,
            steps=0,
            drive_steps=0,
            first_failure=0,
            failed=[["unseated"]],
            late=[],
            work_eV=0.0,
        )
    field = json.loads(start["settings_json"])
    moved = dict(
        start, span_A=case[1], settings_json=prior.encode(dict(field, span_angstrom=case[1]))
    )
    if prior.source(moved, case[-1]) != src:
        raise ValueError("Cannot recover the trial setup")
    return prior.grade(moved, case[-1], release, row)


def window(pay, center, mass):
    if center not in CENTERS or not math.isfinite(mass) or mass <= 0:
        raise ValueError("Unexpected center or mass")
    slots = {
        (shift, j, direction): pay[center + shift, j, direction]
        for shift, (j, direction) in product(OFFSETS, STARTS)
    }
    complete = [k for k in STARTS if all(slots[x, *k] is not None for x in OFFSETS)]
    score = math.fsum(v for v in slots.values() if v is not None) / len(slots)
    return dict(
        center_A=center,
        spans_A=[center + d for d in OFFSETS],
        passes=sum(v is not None for v in slots.values()),
        count=len(complete),
        complete=[list(t) for t in complete],
        both=[j for j in range(16) if all((j, s) in complete for s in prior.DIRECTIONS)],
        work_eV=score,
        work_eV_kDa=score * 1e6 / mass,
    ), slots


def paired(first, second):
    """Positive means an improvement from the first placement to the second."""
    if set(first) != set(second) or set(first) != {(d, *s) for d, s in product(OFFSETS, STARTS)}:
        raise ValueError("Pair by signed start and relative offset")
    gained = []
    lost = []
    common = []
    add = []
    cost = []
    for k in sorted(first):
        a, b = first[k], second[k]
        if a is not None and b is not None:
            common.append(b - a)
        elif b is not None:
            gained.append(list(k))
            add.append(b)
        elif a is not None:
            lost.append(list(k))
            cost.append(a)
    return dict(
        shared=len(common),
        gained=gained,
        lost=lost,
        neither=len(first) - len(common) - len(gained) - len(lost),
        shared_change_eV=math.fsum(common),
        gained_eV=math.fsum(add),
        lost_eV=math.fsum(cost),
    )


def panel(rows, grids):
    if grids not in SETTINGS.values():
        raise ValueError("Unexpected grid subset")
    table = {}
    for wheel in WHEELS:
        mass = prior.design.MASS[wheel]
        credits = {}
        for a, (j, s) in product(SPANS, STARTS):
            v = [rows[wheel, a, j, s, t] for t in grids]
            if any(
                type(r["ok"]) is not bool
                or not math.isfinite(r["work_eV"])
                or r["work_eV"] < 0
                or not r["ok"]
                and r["work_eV"] != 0
                for r in v
            ):
                raise ValueError("Expected a nonnegative work value and zero for a failure")
            credits[a, j, s] = min(r["work_eV"] for r in v) if all(r["ok"] for r in v) else None
        by = []
        for a in SPANS:
            failed = [list(k) for k in STARTS if credits[a, *k] is None]
            by.append(dict(spacing_A=a, passed=len(STARTS) - len(failed), missed=failed))
        original, x = window(credits, ORIGINAL, mass)
        proposed, y = window(credits, NEAR, mass)
        other, _ = window(credits, MID, mass)
        delta = paired(x, y)
        if not math.isclose(
            (proposed["work_eV"] - original["work_eV"]) * len(x),
            delta["shared_change_eV"] + delta["gained_eV"] - delta["lost_eV"],
            abs_tol=1e-10,
        ):
            raise ValueError("Inconsistent paired work")
        table[wheel] = dict(
            by_spacing=by,
            original=original,
            proposed=proposed,
            intermediate=other,
            paired=delta,
            change=proposed["count"] - original["count"],
            work_change_eV_kDa=proposed["work_eV_kDa"] - original["work_eV_kDa"],
        )
    comparisons = {}
    for arm in ("original", "proposed", "intermediate"):
        lhs, rhs = (table[w][arm] for w in WHEELS)
        comparisons[arm] = dict(
            lead=lhs["count"] - rhs["count"],
            work_change_eV_kDa=lhs["work_eV_kDa"] - rhs["work_eV_kDa"],
        )
    return dict(wheels=table, split_vs_parent=comparisons)


def evaluate(old, new):
    if set(old) != set(REFERENCE) or set(new) != set(TRIES):
        raise ValueError("Missing or extra start")
    rows = old | new
    panels = {k: panel(rows, v) for k, v in SETTINGS.items()}
    a = panels["all_three"]["wheels"][CHILD]
    primary = (
        a["proposed"]["count"] == len(STARTS) and a["change"] > 0 and a["work_change_eV_kDa"] > 0
    )
    patch = []
    patterns = {w: Counter() for w in WHEELS}
    for w, span, (j, s) in product(WHEELS, SPANS, STARTS):
        b = [rows[w, span, j, s, t] for t in STEPS]
        code = "".join(str(int(r["ok"])) for r in b)
        patterns[w][code] += 1
        if code != "111":
            patch.append(
                dict(
                    case=[w, span, j, s],
                    flags=code,
                    first_failure=[v["first_failure"] for v in b],
                    causes=[v["failed"] for v in b],
                    late=[v["late"] for v in b],
                )
            )
    return dict(
        primary=primary,
        panels=panels,
        patterns={w: dict(t) for w, t in patterns.items()},
        failures=patch,
    )
