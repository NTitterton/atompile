"""Quasistatic work and failure modes of a loaded gear mesh."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from .surface import DEVIATION, Grid


@dataclass(frozen=True)
class Path:
    """One minimum on each slice through the specified tooth engagement."""

    phase: np.ndarray
    potential: np.ndarray
    rise: np.ndarray
    closest_fraction: np.ndarray
    push_nn: np.ndarray
    equilibrium: np.ndarray
    resisting_ev: float
    tooth_angle: float
    driver_increment: float
    direction: int

    def metrics(self):
        """Finite differences of the equilibrium energy give conservative work, not friction."""
        # E - T*beta = E - T*phase*period + T*alpha*ratio + const.
        q = self.potential
        work_per_step = abs(self.resisting_ev) * self.tooth_angle
        work = work_per_step + np.roll(q, -self.direction, axis=-1) - q
        overload = np.maximum(work, 0.0).mean(axis=-1)
        cycles = self.phase
        follow = self.direction * (cycles - np.roll(cycles, 1, axis=-1))
        return {
            "equilibrium_fraction": self.equilibrium.mean(axis=-1),
            "min_r_over_sigma": self.closest_fraction.min(axis=-1),
            "max_reaction_nn": self.push_nn.max(axis=-1),
            "edge_margin_ev": self.rise.min(axis=-1),
            "max_error_teeth": np.abs(cycles).max(axis=-1),
            "phase_std_teeth": cycles.std(axis=-1),
            "max_step_teeth": np.abs(follow).max(axis=-1),
            "torque_rms_ratio": np.sqrt(np.mean((work / work_per_step - 1.0) ** 2, axis=-1)),
            "peak_input_pn_nm": (np.abs(work).max(axis=-1) / self.driver_increment) * EV_TO_PN_NM,
            "positive_work_ratio": work_per_step / np.maximum(overload, work_per_step),
        }


def gather(table, index):
    return np.take_along_axis(table, index[..., None], axis=-1)[..., 0]


def follow(grid: Grid, observations, load_pn_nm: float, *, deviation=DEVIATION, scale=1.0):
    """Find a loaded minimum within a tooth's phase range at each drive angle.

    Positive load resists the negative output rotation, making the effective
    potential E - load * beta. Use the two tabulated output torques as the
    endpoint derivatives of a cubic Hermite interpolant. If a boundary is
    lower than every interior minimum, retain that boundary and flag failure.
    """
    if not 0 < abs(load_pn_nm) <= 100000 or not 0.95 <= scale <= 1.05:
        raise ValueError("Expected nonzero bounded torque and width")
    deg = np.asarray(deviation, dtype=np.float64)
    if len(deg) < 3 or not np.all(np.diff(deg) > 0):
        raise ValueError("Invalid phase grid")
    raw = np.asarray(observations)
    if raw.shape[-3:] != (len(grid.turn), len(deg), 8) or not np.isfinite(raw).all():
        raise ValueError("Incompatible energy surface")
    load = load_pn_nm / EV_TO_PN_NM
    period = grid.mesh.follower.period
    delta = np.diff(deg) * period
    e = raw[..., 0].astype(float) - load * period * deg
    slope = -raw[..., 5].astype(float) - load
    g0 = slope[..., :-1] * delta
    g1 = slope[..., 1:] * delta
    # Severe overlaps between teeth can give a Hermite interpolant
    # a spurious deep well. Keep the collision-free component containing zero
    # phase, with a restoring force and a resolved bracket. The stricter
    # acceptance test for the selected root is applied separately.
    possible = (g0 <= 0) & (g1 >= 0) & (g1 > g0)
    reachable = (raw[..., 7] >= 0.5) & (raw[..., 0] < 100.0)
    zero = int(np.argmin(np.abs(deg)))
    reachable[..., zero:] = np.logical_and.accumulate(reachable[..., zero:], axis=-1)
    reachable[..., zero::-1] = np.logical_and.accumulate(reachable[..., zero::-1], axis=-1)
    possible &= reachable[..., :-1] & reachable[..., 1:]
    change = np.diff(e, axis=-1)
    c = 3 * change - 2 * g0 - g1
    d = g0 + g1 - 2 * change
    root = np.sqrt(np.maximum(0, c * c - 3 * d * g0))
    t = np.zeros_like(c)
    np.divide(-g0, c + root, out=t, where=possible & (c >= 0) & (c + root > 0))
    np.divide(root - c, 3 * d, out=t, where=possible & (c < 0) & (d > 0))
    t = np.clip(t, 0.0, 1.0)
    minima = e[..., :-1] + t * (g0 + t * (c + t * d))
    possible &= minima >= np.minimum(e[..., :-1], e[..., 1:]) - np.minimum(-g0, g1) - 1e-10
    minima[~possible] = np.inf
    idx = np.argmin(minima, axis=-1)
    potential = gather(minima, idx)
    # Never jump through a collision to another engagement.
    left_index = np.maximum(0, zero - reachable[..., : zero + 1].sum(axis=-1))
    right_index = np.minimum(len(deg) - 1, zero + reachable[..., zero:].sum(axis=-1))
    left_edge = gather(e, left_index)
    right_edge = gather(e, right_index)
    boundary = np.minimum(left_edge, right_edge)
    valid = potential < boundary
    end = np.where(left_edge <= right_edge, left_index, right_index)
    pos = np.where(valid, gather(t, idx), (end == len(deg) - 1).astype(float))
    idx = np.where(valid, idx, np.minimum(end, len(deg) - 2))
    potential = np.minimum(potential, boundary)
    phase = deg[idx] + pos * np.diff(deg)[idx]
    # Bound the distance at the intermediate pose using the chord identity and
    # the maximum distance of any follower site from the axis. At noncontacts
    # both endpoints only certify r/sigma >= 3.
    radius = grid.mesh.follower.radius
    angle = delta[idx]
    frac = np.minimum(raw[..., 7], 3.0).astype(float)
    r0, r1 = gather(frac, idx), gather(frac, idx + 1)
    radius_in_sigmas = radius / (2.65 * scale)
    chord = 2 * radius_in_sigmas * np.sin(angle / 2)
    bound = np.sqrt(
        np.maximum(0, (1 - pos) * r0 * r0 + pos * r1 * r1 - pos * (1 - pos) * chord * chord)
    )
    bound = np.maximum(0.0, bound - radius_in_sigmas * angle**2 / 8)
    # Interpolate forces with the fraction that balances the output load. Exact
    # reevaluation uses fresh pair forces and tighter angular bracketing.
    a, b = gather(slope, idx), gather(slope, idx + 1)
    blend = pos.copy()
    np.divide(-a, b - a, out=blend, where=valid & (b > a))
    reaction2 = np.zeros_like(potential)
    for axis in range(1, 4):
        force = raw[..., axis]
        reaction2 += ((1 - blend) * gather(force, idx) + blend * gather(force, idx + 1)) ** 2
    return Path(
        phase=phase,
        potential=potential,
        rise=boundary - potential,
        closest_fraction=bound,
        push_nn=np.sqrt(reaction2) * EV_PER_ANGSTROM_TO_NN,
        equilibrium=valid,
        resisting_ev=load,
        tooth_angle=period / grid.samples,
        driver_increment=grid.mesh.driver.period / grid.samples,
        direction=1 if load > 0 else -1,
    )


def refined(grid: Grid, span, axial, load_pn_nm, *, scale=1.0, iterations=13):
    """Independent direct-contact correction of the interpolated root and load."""
    if iterations < 1:
        raise ValueError("A direct solve needs at least one iteration")
    field = grid.poses(span, axial, scale=scale)
    path = follow(grid, field, load_pn_nm, scale=scale)
    lower = np.clip(np.searchsorted(DEVIATION, path.phase, side="right") - 1, 0, len(DEVIATION) - 2)
    a, b = DEVIATION[lower], DEVIATION[lower + 1]

    def compute(error):
        poses = grid.mesh.poses(grid.turn, grid.clock + error, span, axial)
        return grid.mesh.contacts(poses, scale=scale)

    for _ in range(iterations):
        mid = (a + b) / 2
        obs = compute(mid)
        left = obs[:, 5] + path.resisting_ev > 0
        a = np.where(left, mid, a)
        b = np.where(left, b, mid)
    phase = np.where(path.equilibrium, (a + b) / 2, path.phase)
    precise = compute(phase)
    potential = precise[:, 0] - path.resisting_ev * grid.mesh.follower.period * phase
    closure = np.abs(precise[:, 5] + path.resisting_ev)
    rise = path.rise + path.potential - potential
    ok = path.equilibrium & (rise > 0) & (closure < max(0.01, 0.01 * abs(path.resisting_ev)))
    direct = Path(
        phase,
        potential,
        rise,
        precise[:, 7],
        np.linalg.norm(precise[:, 1:4], axis=1) * EV_PER_ANGSTROM_TO_NN,
        ok,
        path.resisting_ev,
        path.tooth_angle,
        path.driver_increment,
        path.direction,
    )
    return direct, precise
