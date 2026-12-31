"""Check the handoff at 84 ps and require three windows without restarting."""

from __future__ import annotations

import hashlib
import math
import re
import struct
from itertools import product

from . import shaft_spacing as spacing
from . import sparse_feedback as sparse

base = spacing.base
fb = sparse.fb
NAMES = spacing.prior.NAMES
PIN = "d774ea66226ad8899a687208d2e76f40e50950c8a890ebb892e2eeb3fcfe0555"
PROFILES = (
    ("chosen", "every12"),
    ("chosen", "live"),
    ("chosen", "clock12"),
    ("minus", "every12"),
    ("plus", "every12"),
    ("original", "every12"),
)
TARGET = PROFILES[0]
PANEL = ("chosen", "minus", "plus", "original")
GROUPS = tuple(product(NAMES, range(base.POS), base.PANELS, base.COLD))
LIMIT = 774_144_000
close = fb.close
BASELINE = "step"


def validate(spec):
    tests = dict(
        version="prepared-feedback-1",
        drawings=list(NAMES),
        starts=list(base.COLD),
        steps_fs=[5, 1.25],
        interval_ps=fb.DURATION,
        intervals=base.WINDOWS,
        positions=base.POS,
        feedback_ps=fb.SAMPLES * fb.INTERVAL,
        controller_ps=sparse.width("every12") * fb.INTERVAL,
        fast_ps=fb.INTERVAL,
        motor_pN_nm=fb.MOTOR,
        brake_pN_nm=fb.LOAD,
        axial_A=-5.75,
        original_A=spacing.REF,
        limits_eV=base.seat.CAP,
        jitter_deg=0.5,
        profiles=list(map(list, PROFILES)),
        attempts=len(GROUPS) * len(PROFILES),
        steps_limit=LIMIT,
        traversals=2,
    )
    primary = spec["primary"]
    if (
        any(spec[key] != value for key, value in tests.items())
        or primary["wheel"] != NAMES[0]
        or primary["positions"] != list(spacing.ODD)
        or primary["target"] != 16
        or (primary["setting"], primary["control"]) != TARGET
        or len(GROUPS) != 128
        or len(set(PROFILES)) != 6
    ):
        raise ValueError("Different prepared feedback experiment")


def label(arm):
    return ".".join(arm)


def setup(choice):
    spacing.settings("confirm", choice)
    methods = spacing.labels("confirm", "prepared", choice)
    options = {k: (choice["span_A"], m) for k, m in zip(PANEL[:3], methods, strict=True)}
    return dict(**options, original=(spacing.REF, "nominal"))


def verify_first(source, choice, control, first, end, row, signal):
    """The end of the controlled interval is the origin of the second one."""
    angle, field, charge = choice
    source = dict(source, initial_phase_teeth=angle)
    if angle is None or set(row["result"]) != base.METRICS:
        raise ValueError("Invalid launch or readings")
    if control in ("live", BASELINE):
        grade = fb.check(control, source, row, signal)
    else:
        grade = sparse.check(control, source, row, signal)
    for x in (first, end):
        base.boundary(x, source)
    if first[0] or first[1] or any(first[3:6]):
        raise ValueError("Expected rest on the two prepared gears")
    close(first[13], angle)
    for i, j in ((6, 0), (12, 7)):
        if not math.isclose(first[i], field[j], rel_tol=0, abs_tol=1.0e-7):
            raise ValueError("Different assembly contact")
    if abs(source["torque_pn_nm"]) != fb.MOTOR or source["ratio"] != 0.5:
        raise ValueError("Changed torque or gear ratio")
    close(
        source["target_driver_rad_ps"],
        math.copysign(2 * math.tau / base.TIME, source["torque_pn_nm"]),
    )
    close(first[6], row["peak"]["initial_eV"])
    close(first[12], row["peak"]["initial_gap"])
    m = row["result"]
    close(end[0], m["elapsed_ps"])
    close(end[5], m["load_work_ev"])
    close(end[1], m["driver_turns"] * math.tau)
    close(end[2] - first[2], m["follower_turns"] * math.tau)
    for name, index in (("driver_rad_ps", 3), ("follower_rad_ps", 4), ("contact_eV", 6)):
        close(end[index], row["end"][name])
    if (
        max(abs(x[13]) for x in (first, end)) > m["peak_phase_teeth"] + 1e-10
        or min(first[12], end[12]) + 1e-10 < m["min_r_over_sigma"]
        or max(base.force(x) for x in (first, end)) > m["peak_reaction_nn"] + 1e-8
    ):
        raise ValueError("Inconsistent startup extrema")
    return base.seat.adjusted(charge, grade)


def applied(startup, later, dt):
    """Digest just the half-ps commands that were issued, even on a partial step."""
    n = startup["result"]["steps"] + sum(v["result"]["steps"] for v in later)
    stride = round(fb.INTERVAL / dt)
    count = (n + stride - 1) // stride
    gains = [p[2] for p in startup["travel"][: fb.SAMPLES]]
    if not 0 < len(gains) <= count <= base.TIME * base.WINDOWS / fb.INTERVAL:
        raise ValueError("Invalid number of commands")
    gains.extend([fb.CAP] * (count - len(gains)))
    return hashlib.sha256(struct.pack(f"<{count}d", *gains)).hexdigest()


def measure(row, source, choice, control, moment, signal):
    if control not in ("every12", "live", "clock12", BASELINE):
        raise ValueError("Unexpected startup motor")
    if row is None or "intervals" in row:
        if row is not None and row["intervals"]:
            raise ValueError("No controller record")
        marks = spacing.prior.score(row, choice, source, moment)
        return spacing.assessment(row, marks)
    if (
        set(row) != {"initial", "startup", "boundary", "later", "trace", "commands"}
        or any(not re.fullmatch(r"[a-f0-9]{64}", row[k]) for k in ("trace", "commands"))
        or len(row["later"]) >= base.WINDOWS
        or not math.isfinite(moment)
        or moment <= 0
    ):
        raise ValueError("Incomplete controlled trace")
    first = verify_first(
        source, choice, control, row["initial"], row["boundary"], row["startup"], signal
    )
    grades = [first]
    last = row["boundary"]
    for i, segment in enumerate(row["later"], 1):
        if grades[-1]["status"] != "completed":
            raise ValueError("Unexpected restart after a stop")
        close(last[0], i * base.TIME)
        grades.append(base.window(source, last, segment, moment))
        last = segment["end"]
    if len(grades) < base.WINDOWS and grades[-1]["status"] == "completed":
        raise ValueError("The full drive must continue at the handoff")
    if row["commands"] != applied(row["startup"], row["later"], source["dt_ps"]):
        raise ValueError("Changed applied commands")
    series = [row["startup"], *row["later"]]
    return spacing.assessment(dict(intervals=series), grades)


def pair(rows, control, starts):
    """Compare on the intersection of the same physical successes at both steps."""
    steps = base.PANELS
    positions = tuple(sorted({v[0] for v in starts}))
    by_step = {}
    passed = []
    for h in steps:
        panel = {k: rows[h][k] for k in starts}
        by_step[h] = spacing.panel(panel, positions)
        passed.append(set(by_step[h]["passed"]))
    baseline = {k for k in starts if all(control[h][k]["ok"] for h in steps)}
    current = passed[0] & passed[1]
    common = sorted(baseline & current)
    energy = {}
    for h in steps:

        def amounts(entry, h=h):
            supply = math.fsum(entry[h][key]["supply_eV"] for key in common)
            work = math.fsum(entry[h][key]["work_eV"] for key in common)
            return dict(
                supply_eV=supply, work_eV=work, delivery=work / supply if supply > 0 else None
            )

        energy[h] = dict(constant=amounts(control), feedback=amounts(rows))
    return dict(
        constant={h: spacing.panel({k: control[h][k] for k in starts}, positions) for h in steps},
        starts=len(starts),
        passes=len(current),
        passed=sorted(current),
        disagree=sorted(passed[0] ^ passed[1]),
        first=sum(all(rows[h][k]["first"] for h in steps) for k in starts),
        reference=len(baseline),
        retained=len(common),
        gained=sorted(current - baseline),
        lost=sorted(baseline - current),
        energy=energy,
        by_step=by_step,
    )


def summarize(data, controls):
    panel = set(spacing.prior.JOBS)
    if set(data) != set(NAMES) or set(controls) != set(NAMES):
        raise ValueError("Expected two gears")
    out = {}
    for wheel in NAMES:
        if set(data[wheel]) != set(PROFILES) or set(controls[wheel]) != set(PANEL):
            raise ValueError("Changed motors or controls")
        for family in (data[wheel], controls[wheel]):
            for collection in family.values():
                if set(collection) != set(base.PANELS) or any(
                    set(rows) != panel for rows in collection.values()
                ):
                    raise ValueError("Missing starts or timestep")
        results = {
            label(act): pair(states, controls[wheel][act[0]], panel)
            for act, states in data[wheel].items()
        }
        angles = [TARGET, ("minus", "every12"), ("plus", "every12")]
        stable = set.intersection(*(set(results[label(k)]["passed"]) for k in angles))
        original = {
            j
            for j in panel
            if all(controls[wheel][k[0]][h][j]["ok"] for h, k in product(base.PANELS, angles))
        }
        out[wheel] = dict(
            methods=results,
            all_three=sorted(stable),
            reference_all_three=sorted(original),
            recovered=sorted(stable - original),
            lost=sorted(original - stable),
        )
    odd = set(product(spacing.ODD, base.COLD))
    primary = pair(data[NAMES[0]][TARGET], controls[NAMES[0]]["chosen"], odd)
    return dict(primary=primary, all_odd=primary["passes"] == 16, by_gear=out)
