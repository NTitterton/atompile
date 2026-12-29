"""Calculate free-rim secant stiffness from five independent energy probes.

The scalar amplitude is the moment on the original carbon sites. The
instantaneous moment after deformation is a separate measurement.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .brake import EV_TO_PN_NM, real
from .sectors import TARGET

LEVELS = (500, 1000)
LOADS = (0, 500, -500, 1000, -1000)


def faults(item, limits):
    invalid = []
    defects = []
    for key, limit in limits.items():
        x = item[key]
        if not real(x) or x < 0:
            raise ValueError("Expected finite error magnitudes")
        if x > limit:
            invalid.append(key)
    if not all(real(item[k]) for k in ("shift", "axial_pN_nm", "energy_eV")):
        raise ValueError("Invalid angle, moment or energy")
    if item["solver"]["refine"]["finish"] != "tolerance":
        invalid.append("solver")
    for k in ("inner", "lost_bonds"):
        n = item["contacts"][k]
        if type(n) is not int or n < 0:
            raise ValueError("Invalid count of damaged sites")
        if n:
            defects.append(k)
    return invalid, defects


def stiffness(rows, limits):
    if len(rows) != len(LOADS) or any(
        type(q["nominal_pN_nm"]) is not int or q["nominal_pN_nm"] != load
        for q, load in zip(rows, LOADS, strict=True)
    ):
        raise ValueError("Changed signed loads")
    items = dict(zip(LOADS, rows, strict=True))
    if items[0]["shift"] != 0 or items[0]["axial_pN_nm"] != 0:
        raise ValueError("Expected shifts relative to the same unloaded state")
    invalid = []
    defects = []
    for load, row in items.items():
        bad, broken = faults(row, limits)
        invalid.extend([load, k] for k in bad)
        defects.extend([load, k] for k in broken)
    pairs = {}
    for load in LEVELS:
        a, b = items[load], items[-load]
        u, v = a["shift"], b["shift"]
        if not (u > 0 and v < 0):
            invalid.append([load, "nonpositive response"])
            continue
        delta = u - v
        work = load / EV_TO_PN_NM * delta
        energy = (a["energy_eV"] - items[0]["energy_eV"]) + (b["energy_eV"] - items[0]["energy_eV"])
        values = dict(
            secant_pN_nm=2 * load / delta,
            work_eV=work,
            energy_eV=energy,
            energy_error=2 * energy / work - 1,
            asymmetry=(u + v) / delta,
            moment_fraction=(a["axial_pN_nm"] - b["axial_pN_nm"]) / (2 * load),
        )
        if not all(map(real, values.values())):
            raise ValueError("Nonfinite secant")
        pairs[str(load)] = values

    def k(t):
        return pairs[str(t)]["secant_pN_nm"]

    shift = k(1000) / k(500) - 1 if len(pairs) == len(LEVELS) else None
    return dict(
        status="unresolved" if invalid else "damaged" if defects else "resolved",
        invalid=invalid,
        defects=defects,
        pairs=pairs,
        amplitude_shift=shift,
    )


def compare(parent, edit, estimate):
    """Only compare numerically resolved pairs for which no bond check failed."""
    if not real(estimate):
        raise ValueError("Expected a finite spring prediction")
    out = dict(spring_ppm=estimate, spring_pass=bool(estimate >= TARGET))
    if parent["status"] != "resolved" or edit["status"] != "resolved":
        return dict(**out, grade="unavailable", ppm=None)
    ppm = {}
    for load in map(str, LEVELS):
        r = edit["pairs"][load]["secant_pN_nm"] / parent["pairs"][load]["secant_pN_nm"]
        if not real(r) or r <= 0:
            raise ValueError("Expected positive measured stiffness")
        ppm[load] = (r - 1) * 1e6
    values = list(ppm.values())
    grade = "passed" if min(values) >= TARGET else "missed" if max(values) < TARGET else "mixed"
    return dict(**out, grade=grade, ppm=ppm)


def summary(cases):
    """One row per physical edit and arc. Do not collapse unavailable comparisons."""
    counts = Counter()
    points = []
    for row in cases:
        counts[("pass" if row["spring_pass"] else "miss") + "." + row["grade"]] += 1
        if row["ppm"] is not None:
            points.append([row["spring_ppm"], *(row["ppm"][str(k)] for k in LEVELS)])
    observed = None
    if points:
        x = np.asarray(points)
        observed = dict(
            mean_ppm=x.mean(0).tolist(),
            median_ppm=np.median(x, axis=0).tolist(),
            same_sign=[int(np.count_nonzero(np.sign(x[:, 0]) == np.sign(x[:, i]))) for i in [1, 2]],
            mean_abs_error_ppm=np.mean(np.abs(x[:, 1:] - x[:, 0, None]), axis=0).tolist(),
            max_gap_ppm=float(np.max(np.abs(x[:, 1] - x[:, 2]))),
        )
    return dict(
        count=sum(counts.values()),
        resolved=len(points),
        grades=dict(sorted(counts.items())),
        observed=observed,
    )
