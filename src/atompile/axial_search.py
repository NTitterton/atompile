"""Select one axial placement from even launches and check it at reserved positions."""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path

from . import shaft_spacing as gap

PIN = "651ea5186a3987a1ba4f51b968478d7124ddfb959f49c23484e2d8a5209087c1"
RULE = Path("configs/axial-search.json")
REFERENCE = (79.5, -5.75)
SPANS = tuple(i / 4 for i in range(314, 323))
SHIFTS = (
    -8.0,
    -7.0,
    -5.75,
    -5.0,
    -4.0,
    -3.0,
    -2.0,
    -1.0,
    0.0,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    5.75,
    7.0,
    8.0,
)
MOUNTS = tuple(product(SPANS, SHIFTS))
EVEN, ODD = gap.EVEN, gap.ODD
FIRST, SECOND = gap.prior.NAMES
STEPS = gap.base.PANELS
DIRECTIONS = gap.base.COLD
METHODS = ("nominal", "nominal-minus", "nominal-plus")
STAGES = ("calibrate", "confirm")
ATTEMPTS = (2448, 384)
MAX_STEPS = (987033600, 387072000)


def accounting(window, first_energy):
    """Check the saved calculation, then check a stalled window in the reader's order.

    The torque integrator adds final contact energy before subtracting the
    initial energy. The independent boundary reader takes that difference
    first. Both ways must return the same energy decision. A projection is
    only needed for a rejected speed check, and never changes the record.
    """
    m = window["result"]
    if m["admissible"] or "throughput" not in m["failures"]:
        return window
    kinetic = m["delta_driver_ev"] + m["delta_follower_ev"]
    end_energy = window["end"][6]
    delta = (kinetic + end_energy) - first_energy
    delivered = m["load_work_ev"]
    positive = m["positive_work_ev"]
    work = m["net_work_ev"]
    done = m["status"] == "completed"

    def quantities(change):
        residual = work - delivered - change
        relative = abs(residual) / max(1e-8, positive, delivered, abs(change))
        spent = positive + max(0.0, -change)
        fraction = delivered / spent if done and spent > 1e-10 else None
        good = (
            relative <= 0.005 and fraction is not None and 0 <= fraction <= 1 + 2 * relative + 1e-8
        )
        return residual, relative, fraction, good

    error, ratio, fraction, ok = quantities(delta)
    if (
        delta != m["delta_energy_ev"]
        or error != m["energy_error_ev"]
        or ratio != m["energy_error_fraction"]
        or fraction != m["delivery_fraction"]
        or ok != ("energy" not in m["failures"])
    ):
        raise ValueError("Changed reported energy on a failed speed check")
    _, independent, delivery, other = quantities(kinetic + (end_energy - first_energy))
    if ok != other:
        raise ValueError("Addition order changes the energy verdict")
    # All primitive values, including work, velocity, energy and displacement,
    # are still independently checked by angle_tolerance.window. Preserve all
    # status, threshold and cost fields. Do not change the archived ratios.
    return dict(
        window, result=dict(m, energy_error_fraction=independent, delivery_fraction=delivery)
    )


def boundary_view(row):
    if row is None or not row["intervals"]:
        return row
    first = row["initial"]
    items = []
    for interval in row["intervals"]:
        items.append(accounting(interval, first[6]))
        first = interval["end"]
    return dict(row, intervals=items)


def validate(cfg):
    a = cfg["calibration"]
    b = cfg["confirmation"]
    if (
        cfg["version"] != "axial-search-1"
        or tuple(cfg["gears"]) != (FIRST, SECOND)
        or tuple(cfg["baseline_A"]) != REFERENCE
        or tuple(cfg["spans_A"]) != SPANS
        or tuple(cfg["axial_A"]) != SHIFTS
        or cfg["traversals"] != 2
        or (cfg["motor_pN_nm"], cfg["brake_pN_nm"], cfg["cap_eV"]) != (535, 1070, gap.base.seat.CAP)
        or cfg["windows_ps"] != [gap.base.TIME] * gap.base.WINDOWS
        or cfg["positions"] != 16
        or cfg["alignment"] != METHODS[0]
        or a["gear"] != FIRST
        or a["settings"] != len(MOUNTS)
        or tuple(a["positions"]) != EVEN
        or tuple(a["starts"]) != DIRECTIONS
        or a["step_fs"] != 5
        or tuple(b["positions"]) != ODD
        or b["steps_fs"] != [5, 1.25]
        or b["alignment_errors_deg"] != [0, -0.5, 0.5]
        or (a["launches"], b["launches"]) != ATTEMPTS
        or (a["maximum_steps"], b["maximum_steps"]) != MAX_STEPS
    ):
        raise ValueError("Different axial search protocol")


def mount(choice):
    if (
        type(choice) is not dict
        or set(choice) != {"span_A", "axial_A"}
        or any(type(v) is not float for v in choice.values())
        or (choice["span_A"], choice["axial_A"]) not in MOUNTS
    ):
        raise ValueError("Need one tested span and axial displacement")
    return choice["span_A"], choice["axial_A"]


def schedule(stage, choice=None):
    if stage == "calibrate" and choice is None:
        return [(FIRST, j, d, z) for (d, z), j in product(MOUNTS, EVEN)]
    if stage == "confirm":
        d, z = mount(choice)
        return [(name, j, d, z) for name, j in product((FIRST, SECOND), range(16))]
    raise ValueError("Only a confirmation can use a chosen setting")


def conditions(stage):
    if stage not in STAGES:
        raise ValueError("Unknown stage")
    return (STEPS[:1], METHODS[:1]) if stage == "calibrate" else (STEPS, METHODS)


def rank(r):
    d, z = r["span_A"], r["axial_A"]
    return (
        -r["passes"],
        -len(r["both"]),
        -r["first"],
        -r["credited_eV"],
        (d - REFERENCE[0]) ** 2 + (z - REFERENCE[1]) ** 2,
        d,
        z,
    )


def choose(data):
    if set(data) != set(MOUNTS):
        raise ValueError("Every tested span needs every axial shift")
    entries = []
    for d, z in MOUNTS:
        rows = data[d, z]
        info = gap.panel(rows, EVEN)
        work = math.fsum(rows[k]["work_eV"] for k in info["passed"])
        if not math.isfinite(work) or work < 0:
            raise ValueError("Invalid credited brake work")
        entries.append(dict(span_A=d, axial_A=z, credited_eV=work, **info))
    entries.sort(key=rank)
    best = {k: entries[0][k] for k in ("span_A", "axial_A")}
    return dict(winner=best, ranking=entries)


def confirm(data, choice, previous, original):
    """The primary comparison uses the identical starts at the old selected setting."""
    d, z = mount(choice)
    other = dict(span_A=d, setting="nominal")
    if previous["choice"] != {"span_A": REFERENCE[0], "setting": "nominal"}:
        raise ValueError("Different comparison spacing")
    table = gap.comparison(data, other, original)
    comparisons = {}
    for name in (FIRST, SECOND):
        comparisons[name] = {}
        for subset in ("odd", "even", "all"):
            old = previous["gears"][name][subset]
            new = table["gears"][name][subset]
            a, b = [set(map(tuple, v["settings"]["nominal"]["passed"])) for v in (old, new)]
            if old["starts"] != new["starts"] or ((d, z) == REFERENCE and a != b):
                raise ValueError("Mismatched starts")
            comparisons[name][subset] = dict(
                before=len(a),
                after=len(b),
                gained=sorted(b - a),
                lost=sorted(a - b),
                retained=sorted(a & b),
            )
    primary = comparisons[FIRST]["odd"]
    return dict(
        choice=choice,
        baseline_A=list(REFERENCE),
        primary=primary,
        all_odd=primary["after"] == 16,
        against_spacing=comparisons,
        by_gear=table["gears"],
    )
