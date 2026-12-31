"""Compare brake work and energy under equal mounting budgets for S8 and H16."""

from __future__ import annotations

import math
import re
from collections import Counter
from itertools import product

from . import brake
from . import prepared_feedback as control

PIN = "559a5d95c638b7039147ed65c728d21f32e7abed31c3e0964d7ed8c1945b4726"
base = control.base
EVEN = tuple(range(0, base.POS, 2))
ODD = tuple(range(1, base.POS, 2))
POSITIONS = tuple(range(base.POS))
NAMES = ("intact", "shims", "ring-94", "both-34-042")
BASE, _, REGULAR, TARGET = NAMES
SPANS = (78.0, 79.0, 80.0, 80.5, 81.0, 81.5, 82.0, 82.5, 83.0, 83.5, 84.0, 85.0, 86.0)
SHIFTS = (-5.75, 0.0, 5.75)
REFERENCE = (81.5, -5.75)
MOUNTS = tuple(product(SPANS, SHIFTS))
PROFILES = {
    "chosen": (0.0, "every2"),
    "minus": (-0.25, "every2"),
    "plus": (0.25, "every2"),
    "step": (0.0, "step"),
}
STAGES = ("calibrate", "confirm")
ORDER = (
    "most_passes",
    "most_two_way",
    "most_work_zero_failures",
    "least_squared_displacement",
    "smallest_span",
    "least_axial",
)
CASES = (2496, 1024)
LIMITS = (335_462_400, 1_032_192_000)
EXTRA = (41_932_800, 32_256_000)
STEPS = base.PANELS
DIRECTIONS = base.COLD


def validate(cfg):
    fixed = dict(
        version="common-drive-1",
        drawings=list(NAMES),
        spans_A=list(SPANS),
        axial_A=list(SHIFTS),
        reference_A=list(REFERENCE),
        calibration=list(EVEN),
        test=list(ODD),
        start=list(DIRECTIONS),
        seat="unloaded",
        motor_pN_nm=535,
        brake_rating_pN_nm=1070,
        window_ps=base.TIME,
        supply_eV_per_window=base.seat.CAP,
        update_ps=2,
        handoff_ps=control.fb.CUTOFF,
        step_fs=[5, 1.25],
        windows=[1, base.WINDOWS],
        calibration_step_fs=5,
        order=list(ORDER),
        profiles={k: list(v) for k, v in PROFILES.items()},
        primary=[TARGET, BASE],
        measure="mean_floor_eV_per_window_per_kDa_zero_failures",
        require_full_primary=16,
        require_full_robust=96,
        traversals=2,
        attempts_per_traversal=list(CASES),
        max_trajectory_steps=list(LIMITS),
        max_controller_steps=list(EXTRA),
    )
    if (
        any(cfg[k] != v for k, v in fixed.items())
        or set(cfg) != set(fixed) | {"driver", "followers", "sources"}
        or set(cfg["followers"]) != set(NAMES)
        or STEPS != ("5fs", "1.25fs")
        or tuple(control.NAMES) != (TARGET, REGULAR)
        or control.sparse.width("every2") * control.fb.INTERVAL != 2
        or base.WINDOWS != 3
        or base.TIME != 672
    ):
        raise ValueError("Changed common drive protocol")


def layout(stage, selection=None):
    """Return each distinct job once. Both signs share a fresh seat."""
    if stage == "calibrate" and selection is None:
        return tuple(product(NAMES, range(len(MOUNTS)), EVEN, STEPS[:1]))
    if (
        stage != "confirm"
        or not isinstance(selection, dict)
        or set(selection) != set(NAMES)
        or any(type(i) is not int or not 0 <= i < len(MOUNTS) for i in selection.values())
    ):
        raise ValueError("Require exactly one of the original mounts per pair")
    return tuple(product(NAMES, PROFILES, POSITIONS, STEPS))


def location(name, arm, selection):
    if selection is None:
        a, b = MOUNTS[arm]
        return a, b, "every2", 1
    gap, shift = MOUNTS[selection[name]]
    delta, method = PROFILES[arm]
    return gap + delta, shift, method, base.WINDOWS


def check(row, source, seat, moment, method, windows):
    """Audit both the controlled start and any uninterrupted full-torque intervals."""
    if (
        method not in ("every2", "step")
        or windows not in (1, base.WINDOWS)
        or not math.isfinite(moment)
        or moment <= 0
    ):
        raise ValueError("Invalid drive")
    if row is None or "intervals" in row:
        if row is not None and row["intervals"]:
            raise ValueError("Missing control record")
        grades = control.spacing.prior.score(row, seat, source, moment)
        intervals = []
    else:
        if (
            set(row) != {"initial", "startup", "boundary", "later", "trace", "commands"}
            or any(not re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("trace", "commands"))
            or len(row["later"]) >= windows
        ):
            raise ValueError("Different window count or drive record")
        head = row["startup"]
        end = row["boundary"]
        grades = [
            control.verify_first(
                source,
                seat,
                method,
                row["initial"],
                end,
                head,
                (control.fb.CAP,) * control.fb.SAMPLES,
            )
        ]
        for i, part in enumerate(row["later"], 1):
            if grades[-1]["status"] != "completed":
                raise ValueError("Restarted a stopped trial")
            control.close(end[0], i * base.TIME)
            grades.append(base.window(source, end, part, moment))
            end = part["end"]
        if len(grades) < windows and grades[-1]["status"] == "completed":
            raise ValueError("Missing continuation")
        if control.applied(head, row["later"], source["dt_ps"]) != row["commands"]:
            raise ValueError("Applied commands changed")
        intervals = [a["result"] for a in (head, *row["later"])]
    ok = base.passed(grades, windows)
    failure = next((i for i, g in enumerate(grades) if not g["ok"]), None)
    if ok != (failure is None) or ok and len(intervals) != windows:
        raise ValueError("Inconsistent outcome")
    uniform = 0.0
    if ok:
        for i, (item, g) in enumerate(zip(intervals, grades, strict=True)):
            torque = dict(
                item,
                drive="torque",
                cold=i == 0,
                pitch_ps=42,
                pitches=16,
                dt_ps=source["dt_ps"],
                requested_steps=source["requested_steps"],
                load_pn_nm=2 * source["torque_pn_nm"],
                follower_inertia_ev_ps2=source["follower_inertia_ev_ps2"],
                drag_ev_ps=source["drag_ev_ps"],
            )
            split = brake.measurement(torque, moment_da_a2=moment)
            control.close(split["mean_torque_pN_nm"], g["mean_torque_pN_nm"])
            uniform += split["uniform_eV"]
    steps = sum(x["steps"] for x in intervals)
    prefix = min(steps, round(control.fb.CUTOFF / source["dt_ps"])) if method == "every2" else 0
    return dict(
        ok=ok,
        first=grades[0]["ok"],
        stopped=grades[-1]["status"],
        steps=steps,
        controller_steps=prefix,
        first_failure=failure + 1 if failure is not None else None,
        rejected=[] if ok else grades[failure]["rejected"],
        window_passes=[g["ok"] for g in grades],
        phase=max((x["peak_phase_teeth"] for x in intervals), default=None),
        support_nN=max((x["peak_reaction_nn"] for x in intervals), default=None),
        work_eV=math.fsum(x["load_work_ev"] for x in intervals) / windows if ok else 0.0,
        supply_eV=math.fsum(g["supply_eV"] for g in grades) / windows if ok else None,
        torque_pN_nm=math.fsum(g["mean_torque_pN_nm"] for g in grades) / windows if ok else None,
        uniform_eV=uniform / windows if ok else 0.0,
    )


def total(data, stage):
    index = STAGES.index(stage)
    steps = sum(x["steps"] for x in data.values())
    extra = sum(x["controller_steps"] for x in data.values())
    if len(data) != CASES[index] or steps > LIMITS[index] or extra > EXTRA[index]:
        raise ValueError("Changed trial budget")
    return dict(attempts=len(data), steps=steps, controller_steps=extra)


def order(row):
    span, shift = row["placement_A"]
    distance = (span - REFERENCE[0]) ** 2 + (shift - REFERENCE[1]) ** 2
    return -row["passing"], -row["two_way"], -row["work_eV"], distance, span, shift


def select(data):
    counts = total(data, "calibrate")
    rankings = {}
    selection = {}
    for name in NAMES:
        rows = []
        for i, mount in enumerate(MOUNTS):
            panel = {(j, d): data[name, i, j, STEPS[0], d] for j, d in product(EVEN, DIRECTIONS)}
            hits = [key for key, r in panel.items() if r["ok"]]
            pairs = sum(all((j, d) in hits for d in DIRECTIONS) for j in EVEN)
            work = math.fsum(panel[k]["work_eV"] for k in hits)
            rows.append(
                dict(
                    index=i,
                    placement_A=list(mount),
                    passing=len(hits),
                    two_way=pairs,
                    work_eV=work,
                    failed_checks=dict(Counter(x for r in panel.values() for x in r["rejected"])),
                )
            )
        rankings[name] = sorted(rows, key=order)
        selection[name] = rankings[name][0]["index"]
    return dict(**counts, selection=selection, rankings=rankings)


def aggregate(items, mass):
    """Take the lower work separately for each sign. A miss zeros both versions."""
    if type(mass) is not int or mass <= 0 or not items:
        raise ValueError("Invalid moving mass or start list")
    hits = {}
    mismatches = []
    checks = Counter()
    failures = Counter()
    for k, pair in items.items():
        if set(pair) != set(STEPS):
            raise ValueError("Need two step sizes per start")
        a, b = pair[STEPS[0]], pair[STEPS[1]]
        if a["ok"] != b["ok"]:
            mismatches.append(list(k))
        if not a["ok"] or not b["ok"]:
            checks.update(sorted({code for row in (a, b) for code in row["rejected"]}))
            failures[min(row["first_failure"] for row in (a, b) if not row["ok"])] += 1
            continue
        hits[k] = dict(
            work=min(a["work_eV"], b["work_eV"]),
            uniform=min(a["uniform_eV"], b["uniform_eV"]),
            supply=max(a["supply_eV"], b["supply_eV"]),
            torque=min(a["torque_pN_nm"], b["torque_pN_nm"]),
        )

    def average(field, divisor):
        return math.fsum(r[field] for r in hits.values()) / divisor if divisor else None

    n = len(items)
    score = average("work", n)
    return dict(
        attempts=n,
        passing=len(hits),
        first=sum(all(v["first"] for v in pair.values()) for pair in items.values()),
        two_way=sum(
            all((arm, j, d) in hits for d in DIRECTIONS)
            for arm, j in sorted({k[:2] for k in items})
        ),
        counts_by_step={s: sum(g[s]["ok"] for g in items.values()) for s in STEPS},
        passes_by_direction={d: sum(k[2] == d for k in hits) for d in DIRECTIONS},
        misses=[list(k) for k in items if k not in hits],
        disagreements=mismatches,
        failed_checks=dict(checks),
        first_miss_window={str(k): v for k, v in failures.items()},
        mean_eV=score,
        mean_eV_per_kDa=score * 1e6 / mass,
        uniform_eV_per_kDa=average("uniform", n) * 1e6 / mass,
        torque_with_zeros_pN_nm=average("torque", n),
        accepted=dict(
            mean_eV=average("work", len(hits)),
            mean_torque_pN_nm=average("torque", len(hits)),
            minimum_torque_pN_nm=min((x["torque"] for x in hits.values()), default=None),
            mean_supply_upper_eV=average("supply", len(hits)),
        ),
    )


def pair_delta(a, b):
    """Keep wins, losses and matched successes, including every start and sign."""
    if a.keys() != b.keys() or not a:
        raise ValueError("Unmatched starts")
    both, won, lost = [], [], []
    for k in a:
        ok = [all(row["ok"] for row in rows[k].values()) for rows in (a, b)]
        if all(ok):
            both.append(k)
        elif ok[0]:
            won.append(list(k))
        elif ok[1]:
            lost.append(list(k))

    def difference(key, step):
        return (
            math.fsum(a[k][step][key] - b[k][step][key] for k in both) / len(both) if both else None
        )

    return dict(
        paired=len(a),
        both=len(both),
        only_first=won,
        only_second=lost,
        neither=len(a) - len(both) - len(won) - len(lost),
        mean_difference_on_common_passes={
            s: {
                key: difference(key, s)
                for key in ("work_eV", "supply_eV", "torque_pN_nm", "uniform_eV")
            }
            for s in STEPS
        },
    )


def decide(primary, robust):
    def better(x, quota):
        return (
            x[TARGET]["passing"] == quota
            and x[TARGET]["mean_eV_per_kDa"] > x[BASE]["mean_eV_per_kDa"]
        )

    win = better(primary, 16)
    return dict(primary=win, robust=win and better(robust, 96))


def compare(data, mass):
    counts = total(data, "confirm")

    def panel(n, arm="chosen", positions=POSITIONS):
        # Rename matched fixed-torque starts to make placement keys identical.
        arms = ("chosen", "minus", "plus") if arm == "robust" else (arm,)
        return {
            ("chosen" if a == "step" else a, j, d): {s: data[n, a, j, s, d] for s in STEPS}
            for a, j, d in product(arms, positions, DIRECTIONS)
        }

    groups = dict(
        primary=("chosen", ODD),
        even=("chosen", EVEN),
        nominal=("chosen", POSITIONS),
        minus=("minus", POSITIONS),
        plus=("plus", POSITIONS),
        robust=("robust", POSITIONS),
        step=("step", POSITIONS),
    )
    scores = {}
    pairs = {}
    for key, args in groups.items():
        arms = {n: panel(n, *args) for n in NAMES}
        scores[key] = {n: aggregate(x, mass[n]) for n, x in arms.items()}
        pairs[key] = {n: pair_delta(arms[TARGET], arms[n]) for n in NAMES if n != TARGET}
    return dict(
        **counts,
        decision=decide(scores["primary"], scores["robust"]),
        scores=scores,
        move42_minus_other=pairs,
        effect_of_feedback={n: pair_delta(panel(n), panel(n, "step")) for n in NAMES},
    )
