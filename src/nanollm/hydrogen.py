"""Hydrogen displacement energies and forces for a finite carbon/hydrogen environment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HC = (1.1, 0.45, 1.18, 1.90)
CC = (1.5, 0.40, 1.60, 2.05)
STEP = 0.09
CENTERS = 0.4 + np.arange(25) * STEP
PAIRS = 2 * len(CENTERS)
WIDTH = PAIRS + 24 + 24 + 36


def radial(distance):
    """Tail integral of the centered cubic spline and the force along increasing separation."""
    z = (distance - CENTERS) / STEP
    t = np.minimum(abs(z), 2.0)
    smooth = np.where(t < 1, 2 / 3 - t * t + 0.5 * t**3, (2 - t) ** 3 / 6)
    tail = np.where(t < 1, 0.5 - 2 * t / 3 + t**3 / 3 - t**4 / 8, (2 - t) ** 4 / 24)
    return STEP * np.where(z < 0, 1 - tail, tail), smooth


def leg(r, kind):
    mean, scale, on, off = kind
    t = (r - mean) / scale
    x = max(0, min(1, (r - on) / (off - on)))
    w = (1 - x) ** 3 * (1 + 3 * x + 6 * x * x)
    slope = -30 * (x * (1 - x)) ** 2 / (off - on)
    p = np.array([1.0, t, t * t])
    return w * p, slope * p + w * np.array([0.0, 1.0, 2 * t]) / scale


def angles(cosine):
    z = cosine
    return (
        np.array([1.0, z, (3 * z * z - 1) / 2, (5 * z**3 - 3 * z) / 2]),
        np.array([0.0, 1.0, 3 * z, (15 * z * z - 3) / 2]),
    )


def angular(x, y, *, middle, other):
    """Vectors point outward from the angle center. Return energy and minus d/dR at the H."""
    a, b = np.linalg.norm(x), np.linalg.norm(y)
    if min(a, b) < 1e-10:
        raise ValueError("Coincident atoms")
    u, v = x / a, y / b
    z = u @ v
    p, dp = angles(z)
    f, df = leg(a, HC)
    g, dg = leg(b, other)
    s = np.outer(f, g)
    da = np.outer(df, g)
    db = np.outer(f, dg)
    if other == HC:
        take = np.triu_indices(3)

        def sym(m):
            return 0.5 * (m + m.T)[take]

        s, da, db = sym(s), sym(da), sym(db)
    else:
        s, da, db = s.ravel(), da.ravel(), db.ravel()
    # For H at the angle vertex the two outgoing vectors both decrease with R.
    if middle:
        grad = np.outer(u, da) + np.outer(v, db)
        bend = (v - z * u) / a + (u - z * v) / b
    else:
        grad = -np.outer(u, da)
        bend = -(v - z * u) / a
    force = grad[:, :, None] * p + np.outer(bend, s)[:, :, None] * dp
    return np.outer(s, p).ravel(), force.reshape(3, -1)


def features(numbers, positions, center):
    """All terms involving one tagged H, for a nonperiodic fragment.

    Count a term once even if it involves other hydrogens. Adding per-H energies
    would double count those interactions. Use only for displacing this site.
    """
    z = np.asarray(numbers)
    x = np.asarray(positions, dtype=float)
    if (
        z.ndim != 1
        or x.shape != (len(z), 3)
        or isinstance(center, (bool, np.bool_))
        or not isinstance(center, (int, np.integer))
        or not 0 <= center < len(z)
        or z[center] != 1
        or not np.isin(z, [1, 6]).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Need a carbon/hydrogen fragment and a valid hydrogen index")
    delta = x - x[center]
    r = np.linalg.norm(delta, axis=1)
    valid = np.arange(len(z)) != center
    if np.any(r[valid] < 1e-10):
        raise ValueError("Coincident atoms")
    energy = np.zeros(WIDTH)
    force = np.zeros((3, WIDTH))
    for j in np.flatnonzero(valid & (r < CENTERS[-1] + 2 * STEP)):
        start = 0 if z[j] == 6 else len(CENTERS)
        e, magnitude = radial(r[j])
        col = slice(start, start + len(CENTERS))
        energy[col] += e
        force[:, col] += np.outer(-delta[j] / r[j], magnitude)

    def add(start, d):
        e, f = d
        energy[start : start + len(e)] += e
        force[:, start : start + len(e)] += f

    neighbors = np.flatnonzero((z == 6) & (r < HC[-1]))
    for n, j in enumerate(neighbors):
        for k in neighbors[n + 1 :]:
            add(PAIRS, angular(delta[j], delta[k], middle=True, other=HC))
        d = np.linalg.norm(delta - delta[j], axis=1)
        for k in np.flatnonzero(valid & (np.arange(len(z)) != j) & (d < CC[-1])):
            if z[k] == 1 and d[k] >= HC[-1]:
                continue
            second = HC if z[k] == 1 else CC
            v = angular(-delta[j], delta[k] - delta[j], middle=False, other=second)
            add(PAIRS + (24 if z[k] == 1 else 48), v)
    return energy, force


@dataclass(frozen=True)
class Hydrogen:
    """Linear force-response control. Only the specified atom may move."""

    coefficients: tuple[float, ...]

    def __post_init__(self):
        if len(self.coefficients) != WIDTH or not np.isfinite(self.coefficients).all():
            raise ValueError("Invalid hydrogen coefficients")

    @classmethod
    def load(cls, path, arm="angular"):
        spec = json.loads(Path(path).read_bytes())
        if spec["version"] != "atompile-hydrogen-v1" or arm not in spec["arms"]:
            raise ValueError("Unknown hydrogen control")
        return cls(tuple(spec["arms"][arm]["coefficients"]))

    def force(self, numbers, positions, center):
        """Predict the three components in eV per angstrom."""
        return features(numbers, positions, center)[1] @ self.coefficients

    def change(self, numbers, positions, center, step):
        """Energy change in eV on moving the tagged H by a vector in angstrom."""
        start = features(numbers, positions, center)[0]
        d = np.asarray(step, dtype=float)
        if d.shape != (3,) or not np.isfinite(d).all():
            raise ValueError("Need a finite displacement vector")
        moved = np.array(positions, dtype=float, copy=True)
        moved[center] += d
        return float((features(numbers, moved, center)[0] - start) @ self.coefficients)
