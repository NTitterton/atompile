"""Torque and completion comparisons between fixed, indexed tooth patterns."""

from __future__ import annotations

import math
from collections import Counter
from itertools import product

from . import five_loads as g

PANELS = ("5fs", "1.25fs")
DRIVES = ("speed", "torque")
STARTS = ("moving_forward", "moving_reverse", "cold_forward", "cold_reverse")
POSITIONS = 16


def indices(j):
    """Driver tooth, mounting code and actual H16 register at launch."""
    if type(j) is not int or not 0 <= j < POSITIONS:
        raise ValueError("Invalid starting pair")
    # Start j pitches along the original mesh. Adding eight pitches to
    # the register is equivalent to subtracting eight modulo sixteen.
    return j % 8, 5 + 8 * (j // 8), (5 - j) % 16


def cases(names):
    return product(PANELS, range(POSITIONS), names)


def validate(plan, spec):
    if (
        spec["panels"] != {"5fs": 0.005, "1.25fs": 0.00125}
        or spec["register"] != 5
        or spec["span_A"] != 81.5
        or spec["axial_A"] != -5.75
        or spec["loads_pN_nm"][2] != 925
        or spec["pitch_ps"] != 42
        or spec["pitches"] != 16
        or spec["supply_cap_eV"] != 80
        or spec["support_nN"] != 8
        or tuple(spec["drivers"]) != DRIVES
        or tuple(spec["conditions"]) != STARTS
        or any(
            not plan["drawings"][plan["motion"][k]]["eligible"] for k in ("period-1", "period-16")
        )
    ):
        raise ValueError("Changed service or comparison")
    names = sorted({n for n in plan["motion"].values() if plan["drawings"][n]["eligible"]})
    if (
        len(plan["motion"]) != 12
        or len(names) != 10
        or len({plan["drawings"][k]["drawing"]["follower"] for k in names}) != len(names)
    ):
        raise ValueError("Unexpected motion drawings")
    return names


def unpack(plan, spec, launches):
    names = validate(plan, spec)
    measured = {n: {k: {} for k in PANELS} for n in names}
    for expected, row in zip(cases(names), launches, strict=True):
        panel, j, name = expected
        if (
            row["key"] != list(expected)
            or type(row["key"][1]) is not int
            or set(row) != {"key", "records"}
        ):
            raise ValueError("Missing or substituted launch group")
        start, _, clock = indices(j)
        inertia = plan["drawings"][name]["drawing"]["moment_Da_A2"]
        for (motor, state), rec in zip(product(DRIVES, STARTS), row["records"], strict=True):
            r = rec["result"]
            if (
                set(rec) != {"drive", "start", "result"}
                or rec["drive"] != motor
                or rec["start"] != state
                or (motor == "torque" or r["status"] != "unseated")
                and (
                    r["clock"] != clock
                    or r["span_angstrom"] != spec["span_A"]
                    or r["axial_angstrom"] != spec["axial_A"]
                )
            ):
                raise ValueError("Changed launch, motor or starting register")
            x = g.measure(dict(key=[panel, name, 2, start, motor, state], result=r), spec, inertia)
            measured[name][panel][j, motor, state] = dict(
                **x, status=r["status"], rejected=r["failures" if motor == "torque" else "failed"]
            )
    return measured


def successful(a, b):
    return set(k for k in a if a[k]["ok"] and b[k]["ok"])


def mean(values):
    data = list(values)
    return math.fsum(data) / len(data) if data else None


def compare(reference, other):
    required = set(reference[PANELS[0]])
    if not required or any(
        set(groups[p]) != required for groups in (reference, other) for p in PANELS
    ):
        raise ValueError("Need the same two steps and launches")
    first = successful(*[reference[p] for p in PANELS])
    second = successful(*[other[p] for p in PANELS])
    common = sorted(first & second)

    def summarize(gears):
        return dict(
            **{p: mean(gears[p][k]["mean_torque_pN_nm"] for k in common) for p in PANELS},
            lower=mean(min(gears[p][k]["mean_torque_pN_nm"] for p in PANELS) for k in common),
        )

    a, b = summarize(reference), summarize(other)
    return dict(
        total=len(required),
        passed_reference=len(first),
        passed_candidate=len(second),
        change=len(second) - len(first),
        matched=len(common),
        gained=[list(k) for k in sorted(second - first)],
        lost=[list(k) for k in sorted(first - second)],
        neither=len(required - (first | second)),
        reference_pN_nm=a,
        candidate_pN_nm=b,
        change_pN_nm={k: b[k] - v if v is not None else None for k, v in a.items()},
    )


def service(data, kind):
    if kind not in g.SERVICES:
        raise ValueError("Unknown service")
    return {
        step: {k: v for k, v in states.items() if kind == "both" or k[1] == kind}
        for step, states in data.items()
    }


def describe(panel):
    a, b = [panel[p] for p in PANELS]
    passed = successful(a, b)
    if len(a) != len(b) or not a:
        raise ValueError("Empty results")
    return dict(
        **g.paired(a, b),
        all_pass=len(passed) == len(a),
        both_steps=[list(k) for k in sorted(passed)],
        statuses={p: dict(Counter(v["status"] for v in col.values())) for p, col in panel.items()},
        violations={
            p: dict(Counter(f for v in col.values() for f in v["rejected"]))
            for p, col in panel.items()
        },
        by_pair=[sum(k[0] == j for k in passed) for j in range(POSITIONS)],
    )


def report(plan, spec, launches):
    measured = unpack(plan, spec, launches)
    ref = plan["motion"]["period-1"]
    candidate = plan["motion"]["period-16"]
    outcomes = {}
    for key, cases in measured.items():
        outcomes[key] = {motor: describe(service(cases, motor)) for motor in g.SERVICES}
    main = {
        motor: compare(service(measured[ref], motor), service(measured[candidate], motor))
        for motor in g.SERVICES
    }
    return dict(motion=plan["motion"], primary=main, results=outcomes)
