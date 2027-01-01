"""Does a pass survive a third time step across all five brakes?"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import brake_tolerance as bt
from .fetch import digest

d, loads = bt.d, bt.loads
RULES = Path("configs/brake-steps.json")
PIN = "77866850ab28e7f0c07b8cd4be7e19d47afdf5316695c2c9c8fdd4309b289f4f"
MANIFEST = "93383cb73851476594d0b3d1d140bdb7841bc73bb939696ae0ecd996a3d9b1fd"
OUT = Path("reports/brake-steps.json")
RAW = OUT.with_suffix(".json.gz")
ROLES = ("uniform", "cold")
STEPS = {"2.5fs": 0.0025, "1fs": 0.001}
ORDER = ("5fs", "2.5fs", "1.25fs", "1fs")
OLD = {"uniform": 81, "cold": 78}
RUNS = 1185


def settings():
    if RULES.is_symlink() or digest(RULES) != PIN:
        raise ValueError("Changed step protocol")
    plan = json.loads(RULES.read_bytes())
    if (
        plan["version"] != "brake-steps-1"
        or plan["manifest"] != MANIFEST
        or plan["old_complete"] != OLD
        or plan["reference"] != list(loads.PANELS)
        or plan["steps_ps"] != STEPS
        or plan["roles"] != list(ROLES)
        or plan["runs"] != RUNS
        or plan["disagreements"] != 195
    ):
        raise ValueError("Different steps, fleet or counts")
    for name, pin in plan["sources"].items():
        path = Path(name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed reference " + name)
    return plan


def grid(rows):
    """Each old bit must be traceable. Select all disagreements and all surviving cells."""
    original = {}
    for item in rows:
        role, i = item["role"], item["start"]
        a, b = item["at_5fs"], item["at_1p25fs"]
        if (
            role not in bt.NAMES
            or type(i) is not int
            or not 0 <= i < 128
            or (role, i) in original
            or item["drawing"] != bt.NAMES[role]
            or any(type(k) is not int or not 0 <= k <= 31 for k in (a, b))
            or item["together"] != a & b
            or item["all_five"] is not (a & b == 31)
            or item["split_count"] != (a ^ b).bit_count()
        ):
            raise ValueError("Unexpected wheel, start or paired flags")
        original[role, i] = a, b
    if len(original) != 1024:
        raise ValueError("Need all eight wheels")
    kept = {name: [i for i in range(128) if original[name, i] == (31, 31)] for name in ROLES}
    disputes = {}
    for (name, i), (a, b) in sorted(original.items()):
        for load in range(5):
            if (a ^ b) >> load & 1:
                disputes[name, i, load] = (bool(a >> load & 1), bool(b >> load & 1))
    if len(disputes) != 195 or {k: len(v) for k, v in kept.items()} != OLD:
        raise ValueError("Changed sweep results")
    return kept, disputes


def jobs(kept, disputes):
    fresh = [(r, i, j, s) for r, i, j in sorted(disputes) for s in STEPS]
    panel = [(r, i, j, "1fs") for r in ROLES for i in kept[r] for j in range(5)]
    queue = fresh + panel
    if len(set(queue)) != RUNS or len(queue) != RUNS:
        raise ValueError("Repeated or missing job")
    return queue


def truth(role, i, j, s):
    if (
        type(role) is not str
        or role not in bt.NAMES
        or type(i) is not int
        or not 0 <= i < 128
        or type(j) is not int
        or not 0 <= j < 5
        or s not in ORDER
    ):
        raise ValueError("Bad launch key")
    opening, motor, condition = loads.CODE[i]
    tooth, _, register = loads.old.indices(opening)
    return bt.NAMES[role], opening, motor, condition, tooth, register


def grade_trial(key, raw, spec, drawings):
    name, opening, motor, condition, tooth, clock = truth(*key)
    _, i, j, step = key
    service = dict(spec, panels=spec["panels"] | STEPS)
    if (motor == "torque" or raw["status"] != "unseated") and (
        raw["clock"] != clock
        or raw["span_angstrom"] != service["span_A"]
        or raw["axial_angstrom"] != service["axial_A"]
    ):
        raise ValueError("Different fixture")
    trial = dict(key=[step, name, j, tooth, motor, condition], result=raw)
    score = loads.g.measure(trial, service, drawings[name]["moment_Da_A2"])
    failures = raw["failures" if motor == "torque" else "failed"]
    if score["blocked"]:
        failures = failures + ["energy"]
    if score["ok"] != (not failures and raw["status"] == "completed"):
        raise ValueError("Inconsistent motion status")
    return dict(
        passed=score["ok"],
        status=raw["status"],
        failures=failures,
        steps=raw["steps"],
        supply_eV=score["supply_eV"],
    )


def compare(kept, disputes, answers):
    if set(answers) != set(jobs(kept, disputes)) or any(
        type(v) is not bool for v in answers.values()
    ):
        raise ValueError("Incomplete decisions")
    survivors = {}
    losses = {}
    for r in ROLES:
        failed = {i: [k for k in range(5) if not answers[r, i, k, "1fs"]] for i in kept[r]}
        survivors[r] = [i for i, ds in failed.items() if not ds]
        losses[r] = [dict(start=i, settings=ds) for i, ds in failed.items() if ds]
    cases = []
    for (r, i, j), (a, b) in sorted(disputes.items()):
        bits = [a, answers[r, i, j, "2.5fs"], b, answers[r, i, j, "1fs"]]
        word = "".join("1" if x else "0" for x in bits)
        cases.append(
            dict(
                role=r,
                start=i,
                setting=j,
                passes=word,
                nearer=bits[-1] == b,
                changes=sum(v != w for v, w in zip(bits[:-1], bits[1:], strict=True)),
            )
        )
    aligned = sum(k["nearer"] for k in cases)
    both = sorted(set.intersection(*(set(v) for v in survivors.values())))
    result = {k: len(v) for k, v in survivors.items()}
    ahead = result["uniform"] - result["cold"]
    return dict(
        remaining=result,
        complete=survivors,
        common=both,
        losses=losses,
        difference=ahead,
        success=ahead > 0,
        aligned=aligned,
        patterns=dict(Counter(x["passes"] for x in cases)),
        more_than_one=sum(x["changes"] > 1 for x in cases),
        disputes=cases,
    )
