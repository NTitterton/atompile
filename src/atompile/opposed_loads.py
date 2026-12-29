"""Evaluate a gear under four opposing pairs of loads, in either direction."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from . import shared_states as shared
from .gear_states import close

arc = shared.test
design = shared.design
PAIRS = {f"{j}{j + 4}": (j, j + 4) for j in range(4)}
GROUPS = {**PAIRS, "spread": design.ANGLES}
CASES = tuple((k, n) for k in GROUPS for n in shared.SIGNS)
BODIES = ("reference", "spring-ring", "spring-varied", "updated-240318")


def layout(key):
    group = GROUPS[key]
    return [design.COUNT // len(group) if j in group else 0 for j in design.ANGLES]


def field(z, x, key):
    _, forces = shared.applied(z, x, layout(key))
    # eV per angstrom divided by eV per pN nm, then nanometres to angstroms.
    net = 10000 * forces.sum(axis=0)
    return dict(shares=layout(key), net_pN=net.tolist(), magnitude_pN=float(np.linalg.norm(net)))


def outcome(zero, eligible, step, load, key, reference, limits):
    if reference["shares"] != layout(key):
        raise ValueError("Changed load sharing")
    answer = arc.decision(zero["record"], eligible, step, load, limits)
    if step["record"] is None:
        return answer
    audit = step["audit"]
    readings = audit["readings_mdeg"]
    net = audit["net_pN"]
    if len(readings) != 8 or not all(math.isfinite(x) for x in readings) or len(net) != 3:
        raise ValueError("Bad force or displacement")
    close(max(map(abs, readings)), audit["largest_mdeg"], 1e-9)
    close(design.weights(layout(key)) @ readings, audit["shift"] * design.CONVERT, 1e-8)
    close(audit["work_eV"], audit["shift"] * load / shared.EV_TO_PN_NM, 1e-11)
    for value, target in zip(net, reference["net_pN"], strict=True):
        close(value, load * target / 1000, 1e-8)
    close(math.hypot(*net), reference["magnitude_pN"], 1e-8)
    answer.update(
        sectors_mdeg=readings, largest_mdeg=audit["largest_mdeg"], work_eV=audit["work_eV"]
    )
    return answer


def interval(answers):
    valid = [v["along_mdeg"] for v in answers if v["valid"]]
    return dict(
        tests=len(answers),
        valid=len(valid),
        returns=sum(r["returns"] for r in answers),
        in_band=sum(r["in_band"] for r in answers),
        successes=sum(r["passed"] for r in answers),
        passed=all(r["passed"] for r in answers),
        minimum_mdeg=min(valid, default=None),
        maximum_mdeg=max(valid, default=None),
        worst_mdeg=max(valid) if valid and len(valid) == len(answers) else None,
    )


def evaluate(row, fields, limits):
    if set(row["loads"]) != {f"{k}.{n}" for k, n in CASES} or set(fields) != set(GROUPS):
        raise ValueError("Incomplete load cases")
    zero = row["zero"]
    state = arc.point(zero, 0, limits)
    if state == "stopped" and any(r["record"] is not None for r in row["loads"].values()):
        raise ValueError("Missing common equilibrium")
    attempts = {}
    for key in GROUPS:
        tests = [
            outcome(
                zero,
                state == "resolved",
                row["loads"][f"{key}.{load}"],
                load,
                key,
                fields[key],
                limits,
            )
            for load in shared.SIGNS
        ]
        attempts[key] = dict(**interval(tests), directions=tests)
    pairs = [v for k in PAIRS for v in attempts[k]["directions"]]
    return dict(
        zero=state,
        main=interval(pairs),
        passing_pairs=sum(attempts[k]["passed"] for k in PAIRS),
        layouts=attempts,
    )


def score(roster, records, fields, limits):
    if not roster or set(records) != set(roster):
        raise ValueError("Missing or unexpected gear")
    rows = {}
    all_steps = []
    for key, drawing in roster.items():
        observed = evaluate(records[key], fields, limits)
        mass = drawing["mass_mDa"]
        if type(mass) is not int or mass <= 0:
            raise ValueError("Invalid assembly mass")
        rows[key] = dict(**observed, mass_mDa=mass)
        for d in observed["layouts"].values():
            all_steps.extend(d["directions"])
    winners = sorted((v["mass_mDa"], k) for k, v in rows.items() if v["main"]["passed"])
    return dict(
        gears=rows,
        passes=len(winners),
        lightest=[k for m, k in winners if m == winners[0][0]],
        loaded=interval(all_steps),
        status=dict(Counter(u["status"] for u in all_steps)),
        releases=sum(u["back"] is not None and u["back"]["status"] != "stopped" for u in all_steps),
    )
