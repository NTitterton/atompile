"""Check close contacts at four bushing interfaces and anchor only the remote ends."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .compliance import bushing_mask


def ends(beam, thickness=4.0):
    """Use a material slab measured inward from the far end of each bushing."""
    if not 1 <= thickness <= 8:
        raise ValueError("Select a remote end thickness between 1 and 8 Å")
    on = bushing_mask(beam)
    fixed = np.zeros_like(on)
    counts = {}
    left = 0
    for part in (beam.mesh.driver, beam.mesh.follower):
        z = part.atoms.xyz[:, 2]
        mask = on[left : left + len(z)]
        for sign in (-1, 1):
            depth = sign * z
            zone = (depth > 0) & mask
            positions = depth[zone]
            if not len(positions) or np.ptp(positions) < 2 * thickness:
                raise ValueError("Inconsistent bushing geometry")
            pick = zone & (depth >= positions.max() - thickness)
            if pick.sum() < 12 or np.any(depth[pick] <= 9):
                raise ValueError("Invalid clamped slab")
            counts[part.key + ("+" if sign == 1 else "-")] = int(pick.sum())
            fixed[left : left + len(z)] |= pick
        left += len(z)
    if (fixed & ~on).any() or not 0 < fixed.sum() < on.sum():
        raise ValueError("Unexpected clamp selection")
    return fixed, counts


def contacts(beam, xyz):
    """Find nonbonded H–C pairs across each bushing interface within 1.8 Å."""
    x = np.array(xyz)
    if (
        len(x) != len(beam.driver_ids) + len(beam.follower_ids)
        or x.shape != (len(x), 3)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Missing or nonfinite coordinates")
    mask = bushing_mask(beam)
    left = 0
    found = []
    for part in (beam.mesh.driver, beam.mesh.follower):
        z = part.atoms.numbers
        y = x[left : left + len(z)]
        attached = mask[left : left + len(z)]
        edges = set(map(tuple, np.sort(part.bonds, axis=1)))
        h = np.flatnonzero((z == 1) & ~attached)
        c = np.flatnonzero((z == 6) & attached)
        near = cKDTree(y[c]).query_ball_point(y[h], 1.8)
        for i, neighbors in zip(h, near, strict=True):
            for idx in neighbors:
                j = c[idx]
                if (min(i, j), max(i, j)) in edges:
                    continue
                found.append(
                    dict(
                        rotor=part.key,
                        h_id=int(i + left + 1),
                        c_id=int(j + left + 1),
                        distance=float(np.linalg.norm(y[i] - y[j])),
                    )
                )
        left += len(z)
    return sorted(found, key=lambda row: row["distance"])


def block_motion(beam, start, finish):
    """Summarize the displacements without fitting away a rotation."""
    on = bushing_mask(beam)
    remote, _ = ends(beam)

    def movement(zone):
        values = np.linalg.norm(finish[zone] - start[zone], axis=1)
        return dict(
            count=len(values), rms=float(np.sqrt(np.mean(values**2))), max=float(values.max())
        )

    return dict(ends=movement(remote), interface=movement(on & ~remote), rim=movement(~on))
