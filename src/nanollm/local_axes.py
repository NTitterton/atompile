"""Geometry-only local axes, shared with the isolated single-point energy environment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACTIONS = tuple("ABCDEF")
NAMES = ("+x", "-x", "+y", "-y", "+z", "-z")
SIGNED = np.repeat(np.eye(3), 2, axis=0)
SIGNED[1::2] *= -1
STEPS = (0.005, 0.025)


@dataclass(frozen=True)
class Axes:
    order: np.ndarray
    basis: np.ndarray  # columns in the input frame
    offsets: np.ndarray

    @property
    def moves(self):
        return SIGNED @ self.basis.T

    def render(self, element: str, neighbors: list[str], method: str):
        """Render local integer offsets and lengths in thousandths of an angstrom."""
        lines = [
            f"Choose the force direction on {element} at the origin ({method}).",
            "Local x points to the nearest site. Its plane with the next independent site is xy.",
            "Neighbor x y z distance, in 0.001 Å",
        ]
        for i, xyz in zip(self.order, self.offsets, strict=True):
            values = np.rint(1000 * np.r_[xyz, np.linalg.norm(xyz)].round(10)).astype(int)
            lines.append(neighbors[i] + " " + " ".join(map(str, values)))
        lines.append("  ".join(f"{a} {k}" for a, k in zip(ACTIONS, NAMES, strict=True)))
        lines.append("Return one letter.")
        return "\n".join(lines)


def anchor(delta, r, candidates):
    """Resolve equal-length bonds using their unordered neighbor distance profiles."""
    if not len(candidates):
        return None
    lengths = r[candidates].round(7)
    tied = candidates[lengths == lengths.min()]
    if len(tied) == 1:
        return tied[0]
    pool = delta[r.round(8) <= 5]
    if len(pool) > 2048:
        return None
    choices = sorted(
        (tuple(np.sort(np.linalg.norm(pool - delta[i], axis=1).round(7))), i) for i in tied
    )
    return choices[0][1] if choices[0][0] != choices[1][0] else None


def local(offsets):
    """Choose an oriented orthonormal frame without using forces or original atom IDs.

    Returns None if a radius tie prevents a unique anchor choice, if the environment
    is effectively collinear, or if there are too few sites. Include all periodic
    images to 5 Å before calling. At most eight are retained after canonical ordering.
    """
    delta = np.asarray(offsets, dtype=float)
    if delta.ndim != 2 or delta.shape[1] != 3 or not np.isfinite(delta).all():
        raise ValueError("Expected finite neighbor vectors")
    r = np.linalg.norm(delta, axis=1)
    if np.any(r <= 0.35):
        raise ValueError("Overlapping sites")
    if len(r) < 2:
        return None
    good = np.flatnonzero(r.round(8) <= 5)
    if len(good) < 2:
        return None
    first = anchor(delta, r, good)
    if first is None:
        return None
    x = delta[first] / r[first]
    y = delta - np.outer(delta @ x, x)
    norms = np.linalg.norm(y, axis=1)
    other = anchor(delta, r, good[norms[good] > 0.15 * r[good]])
    if other is None:
        return None
    y = y[other] / norms[other]
    basis = np.stack([x, y, np.cross(x, y)], axis=1)
    rotated = delta[good] @ basis
    a, b, c = rotated.round(8).T
    ordering = np.lexsort((c, b, a, r[good].round(8)))[:8]
    return Axes(good[ordering], basis, rotated[ordering])


def isolated(xyz, center):
    if not 0 <= center < len(xyz):
        raise ValueError("Invalid site")
    keep = np.delete(np.arange(len(xyz)), center)
    axes = local(xyz[keep] - xyz[center])
    if axes is None:
        return None
    return Axes(keep[axes.order], axes.basis, axes.offsets)
