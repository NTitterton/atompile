"""Choose one gear spacing before examining the odd positions."""

from __future__ import annotations

from collections import Counter
from itertools import product

from . import prepared_launch as prior

PIN = "1a0e8c059718da40c46c8fd908bc63a6dcb76a435dbb4e3b751908e7cb3a9fb6"
base = prior.base
FIRST, OTHER = prior.NAMES
REF = 81.5
SPANS = tuple(i / 4 for i in range(314, 329))
EVEN = tuple(range(0, 16, 2))
ODD = tuple(range(1, 16, 2))
RULES = ("nominal", "middle")
# Match the geometry and inertia of each part unless a control decouples them.
PARTS = {
    "drawing": (False, False),
    "driver-only": (True, False),
    "follower-only": (False, True),
    "moments-only": (False, False),
    "coordinates-only": (True, True),
    "prepared": (True, True),
}
CONTROL = tuple(PARTS)[:-1]
PHASES = ("calibrate", "confirm")
ATTEMPTS = (560, 384)
MAX_STEPS = (225_792_000, 387_072_000)


def validate(cfg):
    reference = dict(
        version="shaft-spacing-1",
        drawings=list(prior.NAMES),
        calibration_positions=list(EVEN),
        test_positions=list(ODD),
        start=list(base.COLD),
        original_span_A=REF,
        spans_A=list(SPANS),
        axial_A=-5.75,
        settings=list(RULES),
        diagnoses=list(PARTS),
        motor_pN_nm=535,
        brake_pN_nm=1070,
        window_ps=base.TIME,
        windows=base.WINDOWS,
        supply_limit_eV=base.seat.CAP,
        scan_step_fs=5,
        confirm_steps_fs=[5, 1.25],
        alignment_error_deg=[0, -0.5, 0.5],
        paths_per_traversal=list(ATTEMPTS),
        max_steps_per_traversal=list(MAX_STEPS),
        traversals=2,
    )
    if any(cfg[k] != v for k, v in reference.items()) or base.PANELS != ("5fs", "1.25fs"):
        raise ValueError("Changed gear spacing study")


def settings(stage, choice):
    if stage == "calibrate" and choice is None:
        return [(FIRST, j, part, REF) for part, j in product(CONTROL, EVEN)] + [
            (FIRST, j, "prepared", gap) for gap, j in product(SPANS, EVEN)
        ]
    if (
        stage == "confirm"
        and type(choice) is dict
        and set(choice) == {"span_A", "setting"}
        and choice["setting"] in RULES
        and type(choice["span_A"]) is float
        and choice["span_A"] in SPANS
    ):
        return [
            (n, j, "prepared", choice["span_A"]) for n, j in product(prior.NAMES, range(base.POS))
        ]
    raise ValueError("Need the single registered setting for confirmation only")


def labels(stage, variant, choice):
    if stage == "calibrate":
        return RULES if variant == "prepared" else RULES[:1]
    root = choice["setting"]
    return root, root + "-minus", root + "-plus"


def tasks(stage, choice=None):
    panels = base.PANELS[:1] if stage == "calibrate" else base.PANELS
    groups = [(*k, s, d) for k, s, d in product(settings(stage, choice), panels, base.COLD)]
    if (
        len(groups) != len(set(groups))
        or sum(len(labels(stage, k[2], choice)) for k in groups) != ATTEMPTS[PHASES.index(stage)]
    ):
        raise ValueError("Missing calibration or confirmation cases")
    return groups


def assessment(row, grades):
    """Recover the actual extrema separately from success, even on early stops."""
    intervals = [] if row is None else row["intervals"]
    data = [a["result"] for a in intervals]
    complete = len(data) == 3 and all(a["status"] == "completed" for a in data)
    phase = max((a["peak_phase_teeth"] for a in data), default=None)
    support = max((a["peak_reaction_nn"] for a in data), default=None)
    ok = base.passed(grades, 3)
    if len(grades) != max(1, len(data)) or (ok and not complete):
        raise ValueError("Inconsistent number of intervals")
    failed = next((i for i, v in enumerate(grades, 1) if not v["ok"]), None)
    return dict(
        ok=ok,
        first=base.passed(grades, 1),
        complete=complete,
        within_phase=complete and phase <= 0.30,
        phase=phase,
        support=support,
        steps=sum(a["steps"] for a in data),
        first_failure=failed,
        reasons=grades[failed - 1]["rejected"] if failed else [],
        supply_eV=sum(g["supply_eV"] for g in grades) if ok else None,
        work_eV=sum(r["load_work_ev"] for r in data) if ok else None,
    )


def panel(rows, positions):
    ids = list(product(positions, base.COLD))
    if set(rows) != set(ids) or not ids or len(ids) != len(set(ids)):
        raise ValueError("Count every position and direction once")
    good = [i for i in ids if rows[i]["ok"]]
    both = [j for j in positions if all((j, d) in good for d in base.COLD)]
    order = [rows[i] for i in ids]

    def mean(field):
        return sum(rows[k][field] for k in good) / len(good) if good else None

    def peak(key):
        return max((a[key] for a in order if a[key] is not None), default=None)

    return dict(
        attempts=len(ids),
        passes=len(good),
        passed=good,
        both=both,
        first=sum(a["first"] for a in order),
        complete=sum(a["complete"] for a in order),
        within_phase=sum(a["within_phase"] for a in order),
        worst_phase=peak("phase"),
        peak_support_nN=peak("support"),
        first_failure=[sum(a["first_failure"] == i for a in order) for i in range(1, 4)],
        failures=dict(Counter(label for a in order for label in a["reasons"])),
        mean_pass_supply_eV=mean("supply_eV"),
        mean_pass_work_eV=mean("work_eV"),
    )


def rank(entry):
    """Smaller keys win. A good brake result cannot rescue an invalid launch."""
    delta = entry["span_A"] - REF
    return (
        -entry["passes"],
        -len(entry["both"]),
        -entry["first"],
        -entry["within_phase"],
        abs(delta),
        RULES.index(entry["setting"]),
        delta,
    )


def select(data):
    keys = set(product(SPANS, RULES))
    if set(data) != keys:
        raise ValueError("Expected all spacings and alignment rules")
    table = [
        dict(span_A=gap, setting=mode, **panel(data[gap, mode], EVEN))
        for gap, mode in product(SPANS, RULES)
    ]
    table.sort(key=rank)
    return dict(winner={k: table[0][k] for k in ("span_A", "setting")}, ranking=table)


def decision(data):
    expected = {(FIRST, part, REF, "5fs", "nominal") for part in CONTROL}
    grid = {(FIRST, "prepared", gap, "5fs", m) for gap, m in product(SPANS, RULES)}
    if set(data) != expected | grid:
        raise ValueError("Incomplete diagnostic panel")
    diagnostics = {k: panel(data[FIRST, k, REF, "5fs", "nominal"], EVEN) for k in PARTS}
    return dict(
        **select({(g, m): data[n, p, g, s, m] for n, p, g, s, m in grid}), diagnostics=diagnostics
    )


def comparison(data, choice, original):
    settings("confirm", choice)
    span, setting = choice["span_A"], choice["setting"]
    methods = labels("confirm", "prepared", choice)
    keys = list(product(prior.NAMES, ("prepared",), (span,), base.PANELS, methods))
    if set(keys) != set(data):
        raise ValueError("Expected the same setting at both steps")
    by_gear = {}
    for name in prior.NAMES:
        sections = {}
        for group, positions in (("even", EVEN), ("odd", ODD), ("all", tuple(range(16)))):
            want = set(product(positions, base.COLD))
            by_angle = {}
            overlap = {}
            for m in methods:
                parts = {}
                for step in base.PANELS:
                    raw = data[name, "prepared", span, step, m]
                    if set(raw) != set(prior.JOBS):
                        raise ValueError("Missing or repeated launch")
                    parts[step] = panel({k: raw[k] for k in want}, positions)
                a, b = [set(z["passed"]) for z in parts.values()]
                overlap[m] = a & b
                by_angle[m] = dict(
                    passes=len(a & b), passed=sorted(a & b), disagree=sorted(a ^ b), by_step=parts
                )
            checks = {}
            for m in dict.fromkeys(("nominal", setting)):
                before = prior.original(original[name]["prepared"]["through_window"][m]) & want
                after = overlap[setting]
                checks[m] = dict(
                    before=len(before),
                    after=len(after),
                    retained=len(before & after),
                    gained=sorted(after - before),
                    lost=sorted(before - after),
                )
            all_three = set.intersection(*overlap.values())
            sections[group] = dict(
                starts=len(want),
                settings=by_angle,
                matched=checks,
                all_angles=len(all_three),
                passed_all=sorted(all_three),
            )
        by_gear[name] = sections
    primary = by_gear[FIRST]["odd"]["matched"]["nominal"]
    return dict(choice=choice, primary=primary, all_odd=primary["after"] == 16, gears=by_gear)
