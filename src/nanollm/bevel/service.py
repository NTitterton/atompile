"""Re-index one support and score the same mounting in both directions."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .dynamics import Motion, sampling
from .geometry import assembly


def register(sim: Motion, turns: float, support):
    """Rotate only the fixed drive tube. The prescribed drive path is unaffected."""
    if sim.housing_bound != support.bound():
        raise ValueError("Different support table")
    d = replace(sim.design, input_tube=turns)
    if d == sim.design:
        return sim
    # The tube clearance has been checked analytically for every orientation.
    assembly().meshing(d.mount)
    t = sim.trace.copy()
    new = sampling(support.drive, t[:, 1] - turns * (2 * np.pi))
    t[:, 5] += new[:, 0] - t[:, 19]
    t[:, 6] += new[:, 5] - t[:, 21]
    t[:, 12:15] = new[:, 1:4]
    t[:, 19] = new[:, 0]
    t[:, 21] = new[:, 5]
    return Motion(d, sim.trial, t, sim.housing_bound)


def failures(row, gates):
    loads = row["peak_nn"]
    errors = []
    if row["status"] != "completed":
        errors.append(row["status"])
    if (
        row["relative_error"] > gates["max_energy_error"]
        or not 0.0 <= row["delivery"] <= 1.0 + row["relative_error"] + 1.0e-8
    ):
        errors.append("energy")
    if row["r_over_sigma"] < gates["min_r_over_sigma"]:
        errors.append("clearance")
    if row["bearing_ratio_bound"] < gates["min_r_over_sigma"]:
        errors.append("bearing")
    if abs(row["ratio"] - 1) > gates["max_ratio_deviation"]:
        errors.append("ratio")
    if row["phase_teeth"] > gates["max_phase_teeth"]:
        errors.append("phase")
    if loads["mesh"] > gates["max_mesh_nn"]:
        errors.append("mesh")
    for kind in ("shaft", "guide"):
        if max(loads[kind + "_a"], loads[kind + "_b"]) > gates["max_" + kind + "_nn"]:
            errors.append(kind)
    return errors


def grade(row, gates):
    bad = failures(row, gates)
    return dict(row, violations=bad, credit=0.0 if bad else row["delivery"])


def utility(a, b):
    return 0.75 * np.minimum(a, b) + 0.125 * (a + b)
