"""Test the same two nominal Cold Ring choices at four further loads."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

from . import brake_finals
from . import cut_loads as loads
from .fetch import digest

PIN = "bb075f29e79d341fca742e7d939d7adc408eff80895b3e97243b34f3dfc27206"
RULES = Path("configs/cold-loads.json")
OUT = Path("reports/cold-loads.json")
RAW = OUT.with_suffix(".json.gz")
COLD = "3222010133011131"
EQUAL = "3300101033222033"
PRIOR = "3322010133222233"
UNIFORM = "0" * 16
NAMES = sorted([COLD, EQUAL])
GAINS = ((3, "torque", "cold_reverse"), (7, "torque", "cold_reverse"))
LOSS = (3, "torque", "cold_forward")


def settings(spec):
    if RULES.is_symlink() or digest(RULES) != PIN:
        raise ValueError("Different cold-ring follow-up")
    cfg = json.loads(RULES.read_bytes())
    base = loads.settings(spec)
    if (
        cfg["version"] != "cold-loads-1"
        or cfg["entries"] != dict(cold=COLD, equal=EQUAL)
        or cfg["references"] != dict(previous=PRIOR, uniform=UNIFORM)
        or cfg["mass_mDa"] != loads.MASS
        or cfg["steps_fs"] != base["steps_fs"]
        or any(cfg[k] != spec[k] for k in ("span_A", "axial_A", "supply_cap_eV", "loads_pN_nm"))
    ):
        raise ValueError("Different comparison fleet or fixtures")
    for filename, sha in cfg["sources"].items():
        path = Path(filename)
        if not path.is_file() or path.is_symlink() or digest(path) != sha:
            raise ValueError("Unexpected control " + filename)
    return cfg


def groups():
    return [(p, j, w, i) for j, w, i, p in product(range(16), NAMES, loads.NEW, loads.PANELS)]


def join(drawings, spec, saved, data):
    if sorted(drawings) != NAMES or any(
        v["name"] != k or v["mass_mDa"] != loads.MASS or not v["moment_Da_A2"] > 0
        for k, v in drawings.items()
    ):
        raise ValueError("Changed nominal drawings")
    panels = {w: [{p: {} for p in loads.PANELS} for _ in loads.STEPS] for w in NAMES}
    nominal = [(*k, loads.MID) for k in loads.old.cases(NAMES)]
    for jobs, rows in [(nominal, saved), (groups(), data)]:
        for key, row in zip(jobs, rows, strict=True):
            p, _, name, i = key
            if row["key"] != list(key):
                raise ValueError("Changed motor block")
            out = loads.decode(row, drawings[name]["moment_Da_A2"], spec)
            panels[name][i][p].update(out)
    for series in panels.values():
        loads.robust(series)
    return panels


def step(gear, p):
    if p not in loads.PANELS:
        raise ValueError("Unknown step")
    return {k for k in loads.CODE if all(level[p][k]["ok"] for level in gear)}


def matched(reference, candidate):
    comp = loads.compare(reference, candidate)
    changes = {}
    for p in loads.PANELS:
        a, b = step(reference, p), step(candidate, p)
        changes[p] = len(b) - len(a)
    return dict(summary=comp, both=brake_finals.success(comp, changes))


def grade(controls, panels):
    if sorted(panels) != NAMES or set(controls) != {PRIOR, UNIFORM}:
        raise ValueError("Need two candidates and both controls")
    all_bands = controls | panels
    rates = {w: loads.rates(v) for w, v in all_bands.items()}
    nominal = {k: loads.passed(v[loads.MID]) for k, v in all_bands.items()}
    if (
        rates[UNIFORM]["robust"] != 81
        or rates[PRIOR]["robust"] != 71
        or {k: len(v) for k, v in nominal.items()}
        != {COLD: 120, EQUAL: 118, PRIOR: 119, UNIFORM: 111}
        or nominal[COLD] - nominal[PRIOR] != set(GAINS)
        or nominal[PRIOR] - nominal[COLD] != {LOSS}
    ):
        raise ValueError("Changed known reference grades")
    previous = {w: matched(controls[PRIOR], v) for w, v in panels.items()}
    uniform = {w: matched(controls[UNIFORM], v) for w, v in panels.items()}
    change = previous[COLD]["summary"]["change"]
    transfer = []
    for k in (*GAINS, LOSS):
        result = {name: [k in loads.passed(v) for v in all_bands[name]] for name in (PRIOR, COLD)}
        transfer.append(dict(start=list(k), across=result))
    return dict(
        primary=COLD,
        improved=change > 0,
        change=change,
        transfer=transfer,
        scores=rates,
        versus_previous=previous,
        versus_uniform=uniform,
        equal_to_cold=matched(panels[EQUAL], panels[COLD]),
    )
