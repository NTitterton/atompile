"""Require a start to work at every brake setting and both integration limits."""

from __future__ import annotations

import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

from . import cut_finals as finals
from .fetch import digest

c = finals.cuts
old = finals.old
g = old.g
PANELS = old.PANELS
LOADS = (650, 787.5, 925, 1062.5, 1200)
MID = 2
NEW = (0, 1, 3, 4)
STEPS = range(len(LOADS))
CODE = tuple(finals.grade.pilot.start(i) for i in range(128))
PIN = "27f7225b2f3b30504bf4b575692a5f533ec477ab06c2159ca595da02d8181f55"
RULES = Path("configs/cut-loads.json")
MASS = 115570736


def settings(spec):
    if RULES.is_symlink() or digest(RULES) != PIN:
        raise ValueError("Changed multi-load comparison")
    cfg = json.loads(RULES.read_bytes())
    if (
        cfg["version"] != "cut-loads-1"
        or tuple(cfg["loads_pN_nm"]) != LOADS
        or tuple(spec["loads_pN_nm"]) != LOADS
        or cfg["mass_mDa"] != MASS
        or cfg["prior"] != c.PREVIOUS
        or cfg["reference"] != finals.grade.REFERENCE
        or cfg["primary"] != "neighbors"
        or tuple(cfg["proposals"]) != c.FINAL
        or cfg["reuse"] != MID
        or cfg["steps_fs"] != [spec["panels"][p] * 1000 for p in PANELS]
        or cfg["starts"] != len(CODE)
        or cfg["groups"] != old.POSITIONS
        or set(NEW) != (set(STEPS) - {MID})
    ):
        raise ValueError("Different service or nominees")
    for file, expected in cfg["sources"].items():
        path = Path(file)
        if path.is_symlink() or digest(path) != expected:
            raise ValueError("Changed multi-load source " + file)
    return cfg


def validate_names(names):
    if (
        not 3 <= len(names) <= 6
        or names != sorted(set(names))
        or not {c.PREVIOUS, finals.grade.REFERENCE} <= set(names)
    ):
        raise ValueError("One to four new drawings and the two references required")
    for w in names:
        c.s.number(w)


def keycheck(key, nominal=False):
    step, j, word, i = key
    old.indices(j)
    c.s.number(word)
    if step not in PANELS or type(i) is not int or i not in (STEPS if nominal else NEW):
        raise ValueError("Unexpected step or brake setting")


def groups(names):
    validate_names(names)
    return [(step, j, w, i) for j, w, i, step in product(range(old.POSITIONS), names, NEW, PANELS)]


def decode(row, moment, spec):
    """Check the measurement and canonical launch order independently of acquisition."""
    if type(row) is not dict or set(row) != {"key", "records"} or not isinstance(row["key"], list):
        raise ValueError("Wrong group format")
    step, j, word, i = row["key"]
    keycheck(row["key"], nominal=True)
    start, _, clock = old.indices(j)
    outputs = {}
    for (drive, state), rec in zip(product(old.DRIVES, old.STARTS), row["records"], strict=True):
        if (
            set(rec) != {"drive", "start", "result"}
            or rec["drive"] != drive
            or rec["start"] != state
        ):
            raise ValueError("Unexpected drive or start")
        raw = rec["result"]
        if (drive == "torque" or raw["status"] != "unseated") and (
            raw["clock"] != clock
            or raw["span_angstrom"] != spec["span_A"]
            or raw["axial_angstrom"] != spec["axial_A"]
        ):
            raise ValueError("Changed mounting")
        sample = g.measure(dict(key=[step, word, i, start, drive, state], result=raw), spec, moment)
        if sample["ok"] and not math.isclose(
            raw["load_work_ev"],
            sample["uniform_eV"] + sample["variable_eV"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("Mismatch in output work")
        outputs[j, drive, state] = dict(
            **sample,
            status=raw["status"],
            work_eV=raw["load_work_ev"] if raw["status"] == "completed" else None,
            rejected=raw["failures" if drive == "torque" else "failed"],
        )
    return outputs


def join(drawings, spec, reused, measurements):
    names = sorted(drawings)
    tasks = groups(names)
    if any(v["mass_mDa"] != MASS or v["name"] != k for k, v in drawings.items()):
        raise ValueError("Different gear mass or name")
    panels = {w: [{p: {} for p in PANELS} for i in STEPS] for w in drawings}
    for keys, rows in ((tasks, measurements), (((*q, MID) for q in old.cases(names)), reused)):
        for key, row in zip(keys, rows, strict=True):
            if row["key"] != list(key):
                raise ValueError("Missing or unexpected launch block")
            p, _, w, i = key
            part = decode(row, drawings[w]["moment_Da_A2"], spec)
            panels[w][i][p].update(part)
    return panels


def passed(panel):
    if set(panel) != set(PANELS) or any(set(q) != set(CODE) for q in panel.values()):
        raise ValueError("Need the same complete launch schedule")
    return old.successful(*(panel[p] for p in PANELS))


def robust(band):
    if len(band) != len(LOADS):
        raise ValueError("Incomplete load sweep")
    return set.intersection(*(passed(panel) for panel in band))


def mask(keys):
    if not set(keys) <= set(CODE):
        raise ValueError("Unknown start")
    return f"{sum(1 << i for i, k in enumerate(CODE) if k in keys):032x}"


def rates(band):
    reach = [passed(panel) for panel in band]
    good = robust(band)
    failures = Counter(tuple(i for i, p in enumerate(reach) if k not in p) for k in CODE)
    common = [list(k) for k in CODE if k in good]
    lost = [list(k) for k in CODE if k in reach[MID] - good]
    return dict(
        robust=len(good),
        nominal=len(reach[MID]),
        throughout=common,
        masked=mask(good),
        by_drive={m: sum(k[1] == m for k in good) for m in old.DRIVES},
        nominal_only=lost,
        load_masks=[mask(a) for a in reach],
        counts=[len(a) for a in reach],
        floor=min(map(len, reach)),
        openings=[j for j in range(old.POSITIONS) if sum(k[0] == j for k in good) == 8],
        failure_sets=[dict(indices=list(key), count=v) for key, v in sorted(failures.items())],
        lower_only=[
            list(k)
            for k in CODE
            if k in reach[MID]
            and all(k in reach[i] for i in (3, 4))
            and any(k not in reach[i] for i in (0, 1))
        ],
        at_load=[old.describe(panel) for panel in band],
    )


def energy(band, agreed, panel, loads):
    samples = [band[i][panel][k] for i in loads for k in sorted(agreed)]
    if not samples:
        return None
    if not all(r["ok"] and r["supply_eV"] > 0 for r in samples):
        raise ValueError("Only matched successes can contribute to delivered work")
    values = {
        field: old.mean(r[field] for r in samples)
        for field in ("supply_eV", "work_eV", "uniform_eV", "mean_torque_pN_nm", "power_nW")
    }
    return dict(
        **values,
        samples=len(samples),
        work_fraction=values["work_eV"] / values["supply_eV"],
        uniform_fraction=values["uniform_eV"] / values["supply_eV"],
        minimum_torque_pN_nm=min(q["mean_torque_pN_nm"] for q in samples),
    )


def matched(reference, candidate, common, loads):
    def pair(p):
        a = energy(reference, common, p, loads)
        b = energy(candidate, common, p, loads)
        diff = {k: b[k] - v for k, v in a.items() if k != "samples"} if a is not None else None
        return dict(reference=a, candidate=b, change=diff)

    return {p: pair(p) for p in PANELS}


def compare(reference, candidate):
    first = robust(reference)
    second = robust(candidate)
    common = first & second
    return dict(
        previous=len(first),
        current=len(second),
        matched=len(common),
        change=len(second) - len(first),
        gained=[list(k) for k in CODE if k in second - first],
        lost=[list(k) for k in CODE if k in first - second],
        same=mask(common),
        matched_work=matched(reference, candidate, common, STEPS),
        by_drive={
            m: matched(reference, candidate, {k for k in common if k[1] == m}, STEPS)
            for m in old.DRIVES
        },
        matched_at=[matched(reference, candidate, common, [i]) for i in STEPS],
        all_at=[old.compare(a, b) for a, b in zip(reference, candidate, strict=True)],
    )


def report(panels, proposals):
    validate_names(sorted(panels))
    uniform = finals.grade.REFERENCE
    if (
        set(proposals) != set(c.FINAL)
        or set(panels) - {c.PREVIOUS, uniform} != set(proposals.values())
        or len(passed(panels[uniform][MID])) != 111
        or len(passed(panels[c.PREVIOUS][MID])) != c.THRESHOLD
    ):
        raise ValueError("Different lineup or nominal controls")
    by_word = {w: rates(band) for w, band in panels.items()}
    against = {
        w: compare(panels[c.PREVIOUS], band) for w, band in panels.items() if w != c.PREVIOUS
    }
    primary = proposals["neighbors"]
    change = against[primary]["change"]
    return dict(
        previous=c.PREVIOUS,
        uniform=uniform,
        primary=primary,
        improved=change > 0,
        change=change,
        scores=by_word,
        versus_previous=against,
        versus_uniform=compare(panels[uniform], panels[primary]),
    )
