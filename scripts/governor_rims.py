"""Recover both cutaways in the drive viewer from measured poses and the original shafts."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi, tau

import numpy as np
from scipy.spatial import cKDTree

from nanollm.gears.parts import rotate
from nanollm.transmission import governor_geometry as gg

SCALE = 300
ANGLES = 10000


@dataclass(frozen=True)
class Rim:
    points: np.ndarray
    numbers: np.ndarray
    bonds: np.ndarray
    inner: float
    outer: float

    @classmethod
    def read(cls, shaft, inner, offset, height):
        n = shaft.active // 2
        lower = shaft.xyz[:n]
        upper = shaft.xyz[n : shaft.active]
        if not np.array_equal(shaft.number[:n], shaft.number[n : shaft.active]) or not np.allclose(
            rotate(lower, offset) + [0, 0, height], upper, atol=1e-10, rtol=0
        ):
            raise ValueError("Upper track differs from the rigid transform")
        radius = np.hypot(lower[:, 0], lower[:, 1])
        use = radius >= inner
        if not use.any() or np.count_nonzero(use) >= 32768:
            raise ValueError("Rim outside display capacity")
        ids = np.full(len(shaft.number), -1)
        ids[:n][use] = np.arange(use.sum())
        links = ids[shaft.bonds]
        return cls(
            lower[use],
            shaft.number[:n][use],
            links[(links >= 0).all(1)],
            inner,
            float(radius.max()),
        )

    def pack(self, encode):
        return dict(
            sites=encode(np.column_stack((np.rint(self.points * SCALE), self.numbers))),
            bonds=encode(self.bonds),
        )


class Rims:
    """Retain exact 3D closest pairs, even when their projection is occluded."""

    def __init__(self, bodies):
        self.input = Rim.read(bodies[0], 18.0, pi / 8, 100.0)
        self.output = Rim.read(bodies[gg.FOLLOWER], 80.0, -pi / 32, 93.0)
        self.trees = {}
        for z in (1, 6):
            ids = np.flatnonzero(self.output.numbers == z)
            self.trees[z] = (ids, cKDTree(self.output.points[ids]))

    def pack(self, encode):
        return dict(
            scale=SCALE,
            angles=ANGLES,
            driver=self.input.pack(encode),
            follower=self.output.pack(encode),
        )

    def nearest(self, alpha, beta, span, offset, scale):
        # Work in the output's own frame. The LJ diameter depends on both elements.
        points = self.input.points
        count = len(alpha)
        ca, sa = np.cos(alpha)[:, None], np.sin(alpha)[:, None]
        px = ca * points[:, 0] - sa * points[:, 1] - span[:, None]
        py = sa * points[:, 0] + ca * points[:, 1]
        mask = np.hypot(px, py) < self.output.outer + 8.0
        i, j = np.nonzero(mask)
        co, so = np.cos(beta)[i], np.sin(beta)[i]
        x, y = px[mask], py[mask]
        candidates = np.column_stack((co * x + so * y, -so * x + co * y, points[j, 2] - offset))
        scores = np.full((count, len(points)), np.inf)
        targets = np.full(scores.shape, -1, dtype=np.int32)
        for z, (ids, tree) in self.trees.items():
            distance, ids2 = tree.query(candidates, workers=1)
            diameter = scale * (
                2.65 + 0.375 * ((self.input.numbers[j] == 6).astype(int) + int(z == 6))
            )
            ratio = distance / diameter
            update = ratio < scores[i, j]
            scores[i[update], j[update]] = ratio[update]
            targets[i[update], j[update]] = ids[ids2[update]]
        lower = np.minimum(
            8.0,
            span - max(self.input.outer + self.output.inner, self.output.outer + self.input.inner),
        )
        a = scores.argmin(axis=1)
        idx = np.arange(count)
        values = scores[idx, a]
        b = targets[idx, a]
        if np.any(b < 0) or np.any(values * 3.4 * scale >= lower):
            raise ValueError("Cannot exclude a closer unshown atom")
        return values, a, b

    def samples(self, row, state, span, encode):
        t = state["driver_rad"][span] + ((-row["clock"]) % 32) * pi / 4
        u = state["follower_rad"][span]
        travel = state["travel_angstrom"][span]
        d = row["span_angstrom"] + travel
        offset = row["axial_angstrom"]
        widths = row["contact_scale"]
        left, a, b = self.nearest(t, u, d, offset, widths)
        right, c, e = self.nearest(t + pi / 8, u - pi / 32, d, offset - 7.0, widths)
        if not np.allclose(
            np.minimum(left, right), state["min_r_over_sigma"][span], rtol=0, atol=1e-9
        ):
            raise ValueError("Closest displayed pair disagrees with measured clearance")

        def angle(v):
            return np.remainder(v + pi, tau) - pi

        coords = np.rint(ANGLES * np.column_stack((angle(t), angle(u), travel)))
        return encode(np.column_stack((coords, a, b, c, e)))
