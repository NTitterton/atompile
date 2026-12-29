"""Check a loaded two-gear state, given coordinates, internal forces and bonds.

The torque totals here are calculated without using the optimizer's coordinates
or gradients. Positive holding moments counter negative internal moments.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .brake import EV_TO_PN_NM

NN = EV_TO_PN_NM / 100
SIGMA = np.array([3.4, 3.025, 2.65])
EPS4 = 4 * np.array([0.002843732471143, 0.002064935027177, 0.001499422575693])
OUTER = np.array([2.0, 1.8, 1.7])
INNER = np.array([1.7, 1.3, 1.1])


def norm(a):
    return float(np.linalg.norm(a))


def moment(x, f):
    return math.fsum(np.cross(x, f)[:, 2])


def graph(z, xyz, edges):
    """Proximity screen. Extra near neighbors can occur in the input drawing."""
    n = len(z)
    a, b = np.sort(edges, axis=1).T
    original = n * a.astype(np.int64) + b
    if (
        a.size == 0
        or a.min() < 0
        or b.max() >= n
        or (a == b).any()
        or len(np.unique(original)) != len(original)
    ):
        raise ValueError("Bad topology")
    h = (z == 1).astype(np.int8)
    i, j = cKDTree(xyz).query_pairs(2.0, output_type="ndarray").T
    distances = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    active = distances < OUTER[h[i] + h[j]]
    present = n * i[active] + j[active]
    excess = np.setdiff1d(present, original)
    u, v = excess // n, excess % n
    other = h[u] + h[v]
    d = np.linalg.norm(xyz[u] - xyz[v], axis=1)
    return dict(
        lost=int(np.setdiff1d(original, present).size),
        longest_A=float(np.max(np.linalg.norm(xyz[a] - xyz[b], axis=1))),
        extra_cc=int((other == 0).sum()),
        extra_ch=int((other == 1).sum()),
        extra_hh=int((other == 2).sum()),
        inner=int((d < INNER[other]).sum()),
    )


def interface(z, x, n, axis):
    """Switched pair potential between components, evaluated by neighbor search."""
    near = cKDTree(x[:n]).sparse_distance_matrix(
        cKDTree(x[n:]), float(3 * SIGMA[0] + 1e-6), output_type="ndarray"
    )
    if not len(near):
        raise ValueError("No close atom pairs")
    i = near["i"]
    j = near["j"] + n
    h = (z == 1).astype(np.int8)
    kind = h[i] + h[j]
    s = SIGMA[kind]
    distance = near["v"]
    if np.min(distance) < 0.5:
        raise ValueError("Interpenetrating components")
    t = np.clip((distance / s - 2.16) / 0.84, 0.0, 1.0)
    v = (s / distance) ** 6
    raw = EPS4[kind] * v * (v - 1.0)
    weight = (1.0 - t) ** 2 * (1.0 + 2 * t)
    switched = raw * weight
    radial = EPS4[kind] * 6 * v * (2 * v - 1.0) * weight / distance + raw * 6 * t * (1 - t) / (
        0.84 * s
    )
    f = (x[j] - x[i]) * (radial / distance)[:, None]
    forces = f.sum(axis=0)
    scaled = distance / s
    closest = int(np.argmin(scaled))
    return dict(
        energy_eV=float(switched.sum()),
        nearest_A=float(distance.min()),
        gap=float(scaled[closest]),
        pair=[int(i[closest]), int(j[closest] - n)],
        reactive=int(np.count_nonzero(distance < OUTER[kind])),
        force_eV_A=forces.tolist(),
        support_nN=norm(forces) * NN,
        input_pN_nm=moment(x[i], f) * EV_TO_PN_NM,
        output_pN_nm=-moment(x[j] - axis, f) * EV_TO_PN_NM,
    )


def characterize(body, xyz, forces, *, fixed=False):
    z, old, bonds, hub = body.z, body.x, body.bonds, body.hub
    if (
        xyz.shape != old.shape
        or forces.shape != xyz.shape
        or len(z) != len(old)
        or not np.isin(z, [1, 6]).all()
        or not np.isfinite(xyz).all()
        or not np.isfinite(forces).all()
        or not np.array_equal(hub, (z == 6) & (np.hypot(old[:, 0], old[:, 1]) <= 10))
        or not hub.any()
    ):
        raise ValueError("Invalid body or support")
    x0 = old[hub]
    dx = xyz[hub]
    angle = math.atan2(moment(x0, dx), float((x0[:, :2] * dx[:, :2]).sum()))
    co, sn = math.cos(angle), math.sin(angle)
    rotated = np.column_stack(
        (co * old[:, 0] - sn * old[:, 1], sn * old[:, 0] + co * old[:, 1], old[:, 2])
    )
    if fixed and abs(angle) > 2e-13 or np.max(np.abs(xyz[hub] - rotated[hub])) > 4e-11:
        raise ValueError("Nonrigid hub or shifted input")
    force_hub = forces[hub].sum(axis=0)
    holder = -moment(xyz[hub], forces[hub]) * EV_TO_PN_NM
    overall = -moment(xyz, forces) * EV_TO_PN_NM
    return dict(
        sites=len(old),
        anchors=int(hub.sum()),
        angle_rad=angle,
        total_pN_nm=overall,
        hub_pN_nm=holder,
        remaining_pN_nm=abs(holder - overall),
        mobile_eV_A=norm(forces[~hub]),
        support_nN=norm(force_hub) * NN,
        force_eV_A=forces.sum(axis=0).tolist(),
        deformation_A=float(np.max(np.linalg.norm(xyz - rotated, axis=1))),
        connectivity=graph(z, xyz, bonds),
    )


def evaluate(frame, x, f):
    n = len(frame.driver.z)
    left = characterize(frame.driver, x[:n], f[:n], fixed=True)
    right = characterize(frame.follower, x[n:] - frame.axis, f[n:])
    lj = interface(np.r_[frame.driver.z, frame.follower.z], x, n, frame.axis)
    return dict(
        driver=left,
        follower=right,
        contact=lj,
        net_eV_A=norm(f.sum(axis=0)),
        moment_eV=norm(np.cross(x, f).sum(axis=0)),
        mobile_eV_A=math.hypot(left["mobile_eV_A"], right["mobile_eV_A"]),
        contact_error_nN=norm(np.asarray(right["force_eV_A"]) - lj["force_eV_A"]) * NN,
        contact_error_pN_nm=max(
            abs(left["total_pN_nm"] - lj["input_pN_nm"]),
            abs(right["total_pN_nm"] - lj["output_pN_nm"]),
        ),
    )
