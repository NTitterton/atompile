"""Generate the torque-specific editor's prompt and its physics rewards."""

from __future__ import annotations

import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import features, game, league, program

from . import constant_motor as motor
from . import contest, designer_control, study

CONFIG = game.ROOT / "configs/motor-league.json"
PIN = "e3d98d4c96ab2aa8072c701022c1965555cd99bfcda2281b4a2106e583df4e3c"
ROOT = Path("runs/motor-league")
ARMS = ("motor", "frozen", "known")
PANELS = ("test", "refine", "endurance")
SLOTS = ("warm+", "warm-", "cold+", "cold-")
READINGS = (
    ("ratio_fraction", "ratio"),
    ("throughput", "overall"),
    ("late_throughput", "late"),
    ("peak_reaction_nn", "support"),
    ("min_r_over_sigma", "minimum_gap"),
    ("peak_phase_teeth", "phase"),
)
CODES = {
    "unseated": 1,
    "slipped": 2,
    "collision": 3,
    "energy": 4,
    "clearance": 5,
    "support": 6,
    "ratio": 7,
    "throughput": 7,
    "settled": 7,
    "phase": 8,
}


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Motor search plan changed")
    data = json.loads(CONFIG.read_bytes())
    planned = data["search"]
    baseline = contest.cfg()
    total = planned["lanes"] * (planned["children"] + 1) * 4
    trial = designer_control.settings()
    if (
        data["controls"] != designer_control.PIN
        or data["anchor"] != trial["anchor"]
        or data["reference"] != trial["inputs"]["repair-league"]
        or data["study"] != study.PIN
        or data["motor"] != motor.PIN
        or tuple(planned["arms"]) != ARMS
        or any(
            planned[k] != baseline[k]
            for k in ("seed", "lanes", "rounds", "children", "offers", "pitches", "dt")
        )
        or planned["launches"] != total * planned["rounds"]
        or planned["shared"] != total
        or planned["new_launches"] != len(ARMS) * planned["launches"] - total
        or data["analysis"]["panels"] != motor.settings()["panels"]
        or game.settings()["training"]["shaping"] != 0.05
    ):
        raise ValueError("Incompatible control or unequal simulator budget")
    return data


def report(arm):
    if arm not in ARMS:
        raise ValueError("Unknown motor designer")
    return Path("reports") / f"motor-{arm if arm != 'motor' else 'online'}.json"


def mode(stage):
    cfg = settings()
    if stage in ("search", "validation"):
        source = cfg["search" if stage == "search" else "selection"]
        return dict(pitches=source["pitches"], dt=source["dt"])
    if stage not in PANELS:
        raise ValueError("Unknown motor panel")
    _, n, dt = cfg["analysis"]["panels"][stage]
    return dict(pitches=n, dt=dt)


def fault(row):
    """Physical stop takes precedence over unmeasurable end-of-run checks."""
    if row["status"] != "completed":
        return CODES[row["status"]]
    return min((CODES[v] for v in row["failures"]), default=0)


def diagnosis(results):
    if len(results) != 4:
        raise ValueError("Expected all four motor launches")
    counts = Counter(fault(r) for r in results)
    counts.pop(0, None)
    return min(counts, key=lambda k: (-counts[k], k), default=0)


def vicinity(row):
    if row["status"] != "completed" or "energy" in row["failures"]:
        return 0.0
    limits = settings()["search"]["limits"]
    distance = 0.0
    for key, label in READINGS:
        x = row[key]
        if x is None:
            return 0.0
        if not math.isfinite(x):
            raise ValueError("Nonfinite motor feedback")
        low, high, unit = limits[label]
        distance += max(low - x, 0.0 if high is None else x - high, 0.0) / unit
    return math.exp(-distance)


def project(records):
    """Keep the prescribed-speed league's reward calculation and physical counters."""
    return [dict(**row, utility=vicinity(row)) for row in records]


def reading(name, row):
    if row["status"] == "unseated":
        return f"{name} unseated"

    def show(key, digits):
        x = row[key]
        if x is None:
            return "-"
        text = f"{x:.{digits}f}"
        # Do not round a reading onto a pass threshold from the other side.
        label = dict(READINGS).get(key)
        if label:
            limits = settings()["search"]["limits"][label]
            if float(text) in limits[:2] and float(text) != x:
                return repr(float(x))
        return text

    flags = "bad" if "energy" in row["failures"] else "ok"
    return " ".join(
        [
            name,
            row["status"],
            flags,
            *(show(k, 5) for k, _ in READINGS),
            show("energy_error_fraction", 7),
            show("work_vs_ideal", 5),
        ]
    )


def describe(parent, stress, records):
    """Show the observed machine and the motor test, without any candidate outcomes."""
    if len(records) != 4:
        raise ValueError("Expected four measurements")
    cases = stress.trials()
    observed = [
        dict(**r, cold_start=r["cold"], load_pn_nm=c["load_pn_nm"])
        for r, c in zip(records, cases, strict=True)
    ]
    if any(
        r["pitches"] != 16 or r["cold"] != c["cold"] or r["torque_pn_nm"] != c["load_pn_nm"] / 2
        for r, c in zip(records, cases, strict=True)
    ):
        raise ValueError("Wrong conditioning launch or motor")
    case = cases[0]
    x, y = features.discrete_axes()[2:4]

    def line(axis):
        return " ".join(f"{v:g}" for v in axis)

    return "\n".join(
        [
            "Repair a rigid hydrocarbon gear pair under viscous load. Improve both delivery and reliability.",
            f"S8 driver {program.rotor(0, parent.driver)}",
            f"H16 follower {program.rotor(1, parent.follower)}",
            f"Span {parent.span:.6f} A, axial {parent.axial:.6f} A, register {parent.clock}.",
            f"Trial errors {case['span_delta']:+.4f} {case['axial_delta']:+.4f} A, sigma x{case['scale']:.5f}, start {stress.start}.",
            f"Steady torque +/-{records[0]['torque_pn_nm']:.2f} pN nm. Target {case['pitch_ps']:.3f} ps per pitch for 16 pitches.",
            program.gap(parent, stress, observed),
            "mode state work_check ratio speed late_speed support_nN min_r/sigma peak_phase work_error work/ideal",
            *(reading(label, r) for label, r in zip(SLOTS, records, strict=True)),
            "Pass requires completion, balanced work, min_r/sigma >=.68, support <=8, ratio .95 to 1.05, speed .8 to 1.2, late speed .9 to 1.1 and phase <=.30.",
            "Maximize half mean plus half worst work/ideal capped at one. Failed launches get zero.",
            "Return six contiguous three-digit fields. Most frequent first fault among failures. Use lowest code first and to break ties.",
            "0 all pass, 1 unseated, 2 slipped, 3 collision, 4 work, 5 gap, 6 support, 7 ratio or speed, 8 phase.",
            "Then driver and follower cut IDs. Last give zero-based indices of span increment, axial increment and register increment mod 16.",
            "Cuts include 000 intact, 028 both tips, 059 both flanks and upper and lower rows, 060 all surface rows.",
            "Span increments in A " + line(x),
            "Axial increments in A " + line(y),
            "Clip spacing to 79..83.6 A and axial to -6.9..6.9 A.",
            "Valid cuts for either rotor " + " ".join(f"{v:03d}" for v in program.domains()[1]),
            "Reply with exactly 18 decimal digits. No spaces, labels, punctuation or explanation.",
        ]
    )


def measure(pool, builds, stresses, spec):
    tasks = [
        pool.submit(motor.launch, b, c, spec)
        for b, stress in zip(builds, stresses, strict=True)
        for c in stress.trials()
    ]
    return [[task.result() for task in tasks[i : i + 4]] for i in range(0, len(tasks), 4)]


def verify(data, builds, stresses, spec, *, contacts=False):
    results = []
    for launches, b, stress in zip(data, builds, stresses, strict=True):
        for row, case in zip(launches, stress.trials(), strict=True):
            motor.check(row, b, case, spec, contacts=contacts)
        results.append([row["result"] for row in launches])
    return results


def launches(path, root, builds, stresses, pool, *, contacts=False):
    spec = mode("search")
    key = fingerprint(
        dict(
            origin=root,
            builds=[b.program for b in builds],
            stress=[s.vector for s in stresses],
            mode=spec,
        )
    )
    if not path.exists():
        if pool is None:
            raise ValueError("Missing physical measurements")
        trials = measure(pool, builds, stresses, spec)
        verify(trials, builds, stresses, spec)
        league.store(path, dict(key=key, trials=trials))
    data = league.restore(path)
    if data["key"] != key:
        raise ValueError("Wrong machines or installations")
    return verify(data["trials"], builds, stresses, spec, contacts=contacts)
