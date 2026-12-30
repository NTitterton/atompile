"""Compare a chord with a constrained, piecewise linear path between two observed zeros."""

from __future__ import annotations

import math
import statistics
from collections import Counter

import numpy as np

from . import free_states
from .brake import EV_TO_PN_NM

INTERVALS = 8
SUBDIVISIONS = 8
COUNT = INTERVALS * SUBDIVISIONS
TOLERANCE = 1e-5
FORCE = 1e-6
AXIS = 1e-10
PATHS = ("straight", "bent")
WORK = ("internal", "forward", "reverse", "opposite")


def blend(a, b, t):
    if not math.isfinite(t) or not 0 <= t <= 1:
        raise ValueError("Progress outside the segment")
    return a.copy() if t == 0 else b.copy() if t == 1 else a + (b - a) * t


def position(a, b, knots, index):
    if type(index) is not int or not 0 <= index <= COUNT:
        raise ValueError("Unknown sample")
    if knots is None:
        return blend(a, b, index / COUNT)
    if len(knots) != INTERVALS - 1:
        raise ValueError("Expected all seven knots")
    vertices = [a, *knots, b]
    at = min(index // SUBDIVISIONS, INTERVALS - 1)
    return blend(vertices[at], vertices[at + 1], (index - at * SUBDIVISIONS) / SUBDIVISIONS)


class Line:
    """A signed coordinate for all sites together. The applied forces use the initial drawing."""

    def __init__(self, z, x, a, b, sector):
        self.hub, self.original = free_states.field(z, x, sector)
        _, self.opposite = free_states.field(z, x, (sector + 4) % 8)
        if any(
            v.shape != x.shape
            or v.dtype != np.float64
            or not np.isfinite(v).all()
            or not np.array_equal(v[self.hub], x[self.hub])
            for v in (a, b)
        ):
            raise ValueError("Unexpected reference coordinates or fixed sites")
        self.a = a
        self.b = b
        self.d = b - a
        self.length = float(np.linalg.norm(self.d))
        if not math.isfinite(self.length) or self.length <= 0.02:
            raise ValueError("Indistinct endpoints")
        self.unit = self.d / self.length

    def measure(self, i, y, f):
        if any(
            v.shape != self.d.shape or not np.isfinite(v).all() for v in (y, f)
        ) or not np.array_equal(y[self.hub], self.a[self.hub]):
            raise ValueError("Invalid mobile or hub arrays")
        dx = y - self.a
        progress = float(np.sum(dx * self.unit) / self.length)
        if type(i) is not int or not 0 <= i <= COUNT or abs(progress - i / COUNT) > AXIS:
            raise ValueError("Progress changed")
        direction = float(np.sum(f * self.unit))
        perp = f - direction * self.unit
        error = y - blend(self.a, self.b, i / COUNT)
        return dict(
            progress=progress,
            maximum_A=float(np.linalg.norm(error, axis=1).max()),
            off_axis=float(np.linalg.norm(error) / self.length),
            from_A=float(np.sum(dx * self.original)),
            from_B=float(np.sum((y - self.b) * self.original)),
            opposite_from_B=float(np.sum((y - self.b) * self.opposite)),
            constraint_eV_A=-direction,
            tangential_eV_A=float(np.linalg.norm(perp[~self.hub])),
        )


def work(points, load):
    """Return sampled potentials in eV, measured from the appropriate endpoint."""
    if type(load) is not int or load not in (500, 1000) or len(points) != COUNT + 1:
        raise ValueError("Unknown pulse or sampling grid")
    if any(
        type(p["index"]) is not int
        or p["index"] != i
        or not math.isfinite(p["progress"])
        or abs(p["progress"] - i / COUNT) > AXIS
        for i, p in enumerate(points)
    ):
        raise ValueError("Different path grid")
    ea, eb = points[0]["energy_eV"], points[-1]["energy_eV"]
    factor = load / EV_TO_PN_NM
    columns = {k: [] for k in WORK}
    for point in points:
        e = point["energy_eV"]
        columns["internal"].append(e - ea)
        columns["forward"].append(e - ea - factor * point["from_A"])
        columns["reverse"].append(e - eb + factor * point["from_B"])
        columns["opposite"].append(e - eb + factor * point["opposite_from_B"])
    if any(
        not all(math.isfinite(q) for q in values) or values[0 if k in WORK[:2] else -1] != 0
        for k, values in columns.items()
    ):
        raise ValueError("Nonfinite potential or nonzero work at origin")
    return columns


def curve(points, load, relaxed):
    energy = work(points, load)
    faults = []
    failed = []
    for j, row in enumerate(points):
        for key in ("lost_bonds", "inner"):
            n = row["contacts"][key]
            if type(n) is not int or n < 0:
                raise ValueError("Invalid contact count")
            if n and j not in faults:
                faults.append(j)
        residual = row["tangential_eV_A"]
        if any(
            not math.isfinite(row[k]) or row[k] < 0
            for k in ("tangential_eV_A", "maximum_A", "off_axis")
        ):
            raise ValueError("Invalid path residual")
        if relaxed and 0 < j < COUNT and j % SUBDIVISIONS == 0 and residual > FORCE:
            failed.append(j)
        if (j == 0 or j == COUNT or not relaxed) and row["maximum_A"] > AXIS:
            raise ValueError("Different endpoints or chord")
    gaps = {k: max(y) for k, y in energy.items()}
    return dict(
        damaged=faults,
        unresolved=failed,
        valid=not (faults or failed),
        peak_eV=gaps,
        at={k: y.index(gaps[k]) for k, y in energy.items()},
        peak_from_B_eV=gaps["internal"] - energy["internal"][-1],
        maximum_A=max(r["maximum_A"] for r in points),
        longest_relative=max(r["off_axis"] for r in points),
        initial_energy_eV=points[0]["energy_eV"],
        final_energy_eV=points[-1]["energy_eV"],
    )


def compare(rows, load):
    if set(rows) != set(PATHS):
        raise ValueError("Missing path")
    for i in [0, COUNT]:
        if rows["straight"][i] != rows["bent"][i]:
            raise ValueError("Mismatched endpoints")
    branches = {k: curve(rows[k], load, k == "bent") for k in PATHS}
    ok = all(y["valid"] for y in branches.values())
    delta = (
        {k: branches["straight"]["peak_eV"][k] - branches["bent"]["peak_eV"][k] for k in WORK}
        if ok
        else None
    )
    return dict(resolved=ok, changes_eV=delta, paths=branches)


def totals(results):
    if not results:
        raise ValueError("Need at least one history")
    pairs = [u["changes_eV"] for u in results.values() if u["resolved"]]

    def count(name):
        xs = [p[name] for p in pairs]
        counts = Counter(
            "lower" if x > TOLERANCE else "higher" if x < -TOLERANCE else "tied" for x in xs
        )
        return dict(
            **{k: counts[k] for k in ("lower", "tied", "higher")},
            median_eV=statistics.median(xs) if xs else None,
        )

    return dict(
        total=len(results),
        resolved=len(pairs),
        unresolved=len(results) - len(pairs),
        comparisons={key: count(key) for key in WORK},
    )
