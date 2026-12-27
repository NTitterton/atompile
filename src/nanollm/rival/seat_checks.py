"""Audit a loaded gear pair from atom positions, forces and the solver history."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from nanollm.bevel.elastic import EPS4, SIGMA
from nanollm.gears import parts
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN as NN
from nanollm.mechanics import EV_TO_PN_NM as PN

from . import seating as seat


def independent(frame, x):
    """Rebuild nonbonded inter-rotor forces and both moments by a second pair search."""
    k = frame.split
    pairs = cKDTree(x[:k]).sparse_distance_matrix(
        cKDTree(x[k:]), 3 * max(SIGMA), output_type="ndarray"
    )
    if not len(pairs):
        raise ValueError("Separated rotors")
    i, j = pairs["i"], k + pairs["j"]
    h = (frame.numbers == 1).astype(np.int8)
    kind = h[i] + h[j]
    r = pairs["v"]
    sigma = SIGMA[kind]
    if not np.min(r) > 0:
        raise ValueError("Collapsed pair")
    u = np.clip((r / sigma - 2.16) / 0.84, 0.0, 1.0)
    switch = (1.0 - u) ** 2 * (1.0 + 2 * u)
    slope = 6 * u * (1 - u) / (0.84 * sigma)
    power = (sigma / r) ** 6
    coeff = EPS4[kind] * power * (slope * (power - 1) + switch * 6 * (2 * power - 1) / r) / r
    forces = coeff[:, None] * (x[j] - x[i])
    return dict(
        min_over_sigma=float(np.min(r / sigma)),
        nn=(forces.sum(axis=0) * NN).tolist(),
        output_pn_nm=float(np.cross(x[j] - frame.center, forces)[:, 2].sum()) * PN,
        driver_pn_nm=float(np.cross(x[i], -forces)[:, 2].sum()) * PN,
        energy_ev=float((EPS4[kind] * power * (power - 1) * switch).sum()),
    )


def reaction(frame, x, f):
    expected = independent(frame, x)
    actual = seat.balance(frame, x, f)
    summed = NN * f[frame.split :].sum(axis=0)
    moment = np.cross(x, f).sum(axis=0) * PN
    return dict(
        **actual,
        gap=seat.contacts(frame, x),
        bare=expected,
        imbalance_nn=float(np.linalg.norm(f.sum(axis=0)) * NN),
        imbalance_pn_nm=float(np.linalg.norm(moment)),
        bare_error_nn=float(np.linalg.norm(summed - expected["nn"])),
        bare_error_pn_nm=abs(actual["mesh_pn_nm"] - expected["output_pn_nm"]),
    )


def residual(frame, xyz, alpha):
    """Core rotations and displacements outside the prescribed rigid motion."""
    x = frame.x
    k = frame.split
    y = xyz.copy()
    y[k:] = parts.rotate(xyz[k:] - frame.center, -alpha) + frame.center
    if not np.allclose(x[frame.fixed], y[frame.fixed], atol=2.0e-9, rtol=0):
        raise ValueError("Core moved relative to its imposed shaft")
    rims = []
    for group, origin in ((slice(k), np.zeros(3)), (slice(k, None), frame.center)):
        start = x[group] - origin
        end = y[group] - origin
        r = np.linalg.norm(start[:, :2], axis=1)
        take = r >= np.quantile(r, 0.90)
        a, b = start[take, :2].copy(), end[take, :2].copy()
        shift = b.mean(0) - a.mean(0)
        a -= a.mean(0)
        b -= b.mean(0)
        angle = math.atan2(
            float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])), float((a * b).sum())
        )
        rims.append(dict(relative_rad=angle, xy_shift_a=shift.tolist()))
    return dict(maximum_a=float(np.linalg.norm(x - y, axis=1).max()), rims=rims)


def probe(frame, x, compute, h):
    """A signed total energy derivative with the entire follower rotated at once."""
    if not 0 < h <= 1.0e-4:
        raise ValueError("Invalid slope interval")
    values = []
    k = frame.split
    for da in (-h, h):
        point = x.copy()
        point[k:] = parts.rotate(x[k:] - frame.center, da) + frame.center
        energy, f = compute(point)
        values.append([energy, seat.twist(point[k:] - frame.center, f[k:]) * PN])
    return np.array(values)


def exclusions(graph):
    return [name for name in ("inner", "cross", "missing") if graph[name]]


def validate(frame, settings, solver, arrays):
    if set(arrays) != {"start", "force", "loaded", "final_force", "history", "probe"}:
        raise ValueError("Wrong force archive")
    if any(v.dtype != np.float64 or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Expected finite double precision records")
    if any(arrays[k].shape != frame.x.shape for k in ("start", "loaded", "force", "final_force")):
        raise ValueError("Changed particle count")
    x, y = arrays["start"], arrays["loaded"]
    f, g = arrays["force"], arrays["final_force"]
    hist = arrays["history"]
    steps = arrays["probe"]
    opt = settings["solver"]
    if not np.allclose(x, frame.x, rtol=0, atol=2.0e-9) or steps.shape != (2, 2):
        raise ValueError("Inconsistent opening or angle probes")
    if hist.ndim != 2 or hist.shape[1] != 6 or len(hist) == 0 or hist[0, 1] != 0.0:
        raise ValueError("Bad optimization history")
    i = solver["index"]
    lo, hi = seat.bounds(frame, opt["budget"])
    if (
        i != int(hist[:, 2].argmin())
        or not 0 <= solver["iterations"] <= opt["limit"]
        or not solver["iterations"] < len(hist)
        or np.min(hist[:, 1]) < lo - 1.0e-12
        or np.max(hist[:, 1]) > hi + 1.0e-12
        or np.min(hist[:, 3]) < 0
        or not np.allclose(
            hist[:, 2], hist[:, 0] - hist[:, 1] * frame.load / PN, atol=1.0e-9, rtol=0
        )
    ):
        raise ValueError("Inconsistent loaded energy or bounds")
    start = reaction(frame, x, f)
    end = reaction(frame, y, g)
    for row, obs in ((hist[0], start), (hist[i], end)):
        if not np.allclose(
            row[3:],
            [obs["free_ev_a"], obs["mesh_pn_nm"], obs["core_pn_nm"]],
            rtol=1.0e-11,
            atol=1.0e-6,
        ):
            raise ValueError("Different gradients in trace")
    bare = start["bare"]
    if (
        not np.allclose(
            [*bare["nn"], bare["driver_pn_nm"], bare["output_pn_nm"]],
            [*(NN * np.array(frame.rigid[1:4])), *(PN * np.array(frame.rigid[4:6]))],
            rtol=1.0e-8,
            atol=1.0e-6,
        )
        or abs(bare["energy_ev"] - frame.rigid[0]) > 1.0e-7
    ):
        raise ValueError("Rigid contact replay failed")
    angle = float(hist[i, 1])
    shift = residual(frame, y, angle)
    h = settings["probe_rad"]
    fd = float(steps[0, 0] - steps[1, 0]) * PN / (2 * h)
    stiffness = float(steps[0, 1] - steps[1, 1]) / (2 * h)
    fault = exclusions(end["gap"])
    if exclusions(start["gap"]):
        raise ValueError("Unsafe geometry was integrated")
    if end["free_ev_a"] > opt["target"]:
        fault.append("free_force")
    if max(end["mesh_error_pn_nm"], end["core_error_pn_nm"]) > opt["torque"]:
        fault.append("torque")
    if min(hi - angle, angle - lo) < 1.0e-7:
        fault.append("angle_stop")
    if max(end["core_nn"], end["resultant_nn"]) > settings["support_nn"]:
        fault.append("support")
    if stiffness <= 0:
        fault.append("nonrestoring")
    if abs(fd - end["mesh_pn_nm"]) > settings["slope_pn_nm"]:
        fault.append("slope")
    for state in (start, end):
        if state["imbalance_nn"] > 1.0e-6 or state["imbalance_pn_nm"] > 1.0e-3:
            raise ValueError("Unbalanced total force or torque")
    return dict(
        rigid=start,
        settled=end,
        delta_teeth=angle / frame.period,
        movement=shift,
        energy_drop_ev=float(hist[0, 2] - hist[i, 2]),
        slope_pn_nm=fd,
        curvature_pn_nm_rad=stiffness,
        slope_error_pn_nm=abs(fd - end["mesh_pn_nm"]),
        failed=fault,
        accepted=not fault,
        evaluations=len(hist),
    )
