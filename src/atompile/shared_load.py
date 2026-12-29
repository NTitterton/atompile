"""Eight load ports on a free H16 rim. Project displacement, then allocate torque."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from . import free_states, gear_states, rim_arcs, rim_responses

ANGLES = tuple(range(8))
COUNT = 10**9
CONVERT = 180_000 / math.pi
BASE = {"opposite": (0, 4), "cross": (0, 2, 4, 6), "uniform": ANGLES}
CHOSEN = {"four": 4, "eight": 8}
LAYOUTS = (*BASE, *CHOSEN)
AMPLITUDES = (500, 1000)
BODIES = rim_arcs.BODIES


def unit(z, x):
    return np.stack([free_states.field(z, x, j)[1] for j in ANGLES])


def weights(integers):
    if (
        not isinstance(integers, list)
        or len(integers) != 8
        or any(type(v) is not int or not 0 <= v <= COUNT for v in integers)
        or sum(integers) != COUNT
    ):
        raise ValueError("Expected eight nonnegative load shares summing to one")
    return np.array(integers, dtype=float) / COUNT


def fractions(v):
    v = np.asarray(v, dtype=float)
    if v.shape != (8,) or not np.isfinite(v).all() or (v < 0).any() or abs(v.sum() - 1) > 1e-9:
        raise ValueError("Invalid assigned torque")
    scaled = v / v.sum() * COUNT
    base = np.floor(scaled).astype(np.int64)
    places = COUNT - int(base.sum())
    if not 0 <= places <= 8:
        raise ValueError("Shares do not add up")
    order = sorted(ANGLES, key=lambda k: (-(scaled[k] - base[k]), k))
    base[order[:places]] += 1
    if np.max(np.abs(weights(base.tolist()) - v)) > 2e-9:
        raise ValueError("Changed distribution")
    return base.tolist()


def projections(fields, dy):
    """All angular readings in millidegrees, relative to a common relaxed pose."""
    if (
        dy.ndim != 2
        or dy.shape[1] != 3
        or fields.shape != (8, *dy.shape)
        or not np.isfinite(fields).all()
        or not np.isfinite(dy).all()
    ):
        raise ValueError("Wrong atomic displacements")
    return np.einsum("pij,ij->p", fields, dy) * CONVERT


def motion(fields, zero, dy, j):
    """Equal site weights. Fit t + theta (z cross x) to the in-plane displacement."""
    if (
        type(j) is not int
        or j not in ANGLES
        or zero.shape != dy.shape
        or not np.isfinite(zero).all()
    ):
        raise ValueError("Unknown loaded sector or reference")
    raw = projections(fields, dy)
    sites = fields.any(axis=2).any(axis=0)
    v = np.cross([0.0, 0.0, 1.0], zero[sites])[:, :2]
    w = dy[sites, :2]
    if not len(v):
        raise ValueError("Empty rim")
    offset = v.mean(axis=0)
    center = w.mean(axis=0)
    centered = v - offset
    den = np.square(centered).sum()
    if den <= 0:
        raise ValueError("No lever arm")
    angle = float(np.sum(centered * (w - center)) / den)
    translation = center - angle * offset
    residual = w - translation - angle * v
    probe = fields[j, sites, :2]
    pieces = (
        np.array([np.sum(probe * translation), np.sum(probe * angle * v), np.sum(probe * residual)])
        * CONVERT
    )
    if (
        abs(pieces.sum() - raw[j]) > 1e-8
        or np.linalg.norm(residual.mean(axis=0)) > 1e-10
        or abs(np.sum(centered * residual)) > 1e-7
    ):
        raise ValueError("Motion does not decompose")
    return dict(
        readings_mdeg=raw.tolist(),
        center_translation_A=translation.tolist(),
        rotation_mdeg=angle * CONVERT,
        projection_mdeg=dict(
            zip(("translation", "rotation", "residual"), pieces.tolist(), strict=True)
        ),
        rms_residual_A=math.sqrt(np.sum(residual**2) / len(residual)),
    )


def response(readings, amp):
    if amp not in AMPLITUDES:
        raise ValueError("Unknown design load")
    matrix = np.stack(
        [
            np.subtract(
                readings[f"{j}.{amp}"]["readings_mdeg"], readings[f"{j}.{-amp}"]["readings_mdeg"]
            )
            for j in ANGLES
        ],
        axis=1,
    ) * (500 / amp)
    if matrix.shape != (8, 8) or not np.isfinite(matrix).all():
        raise ValueError("Incomplete compliance matrix")
    symmetric = (matrix + matrix.T) * 0.5
    eigen = np.linalg.eigvalsh(symmetric)
    if eigen[0] <= 1e-8:
        raise ValueError("Cannot use the convex allocation model")
    return matrix, dict(
        matrix_mdeg=matrix.tolist(),
        eigenvalues_mdeg=eigen.tolist(),
        maximum_reciprocity_gap_mdeg=float(np.max(np.abs(matrix - matrix.T))),
    )


def candidate(q, forces, active, balanced):
    """Solve the convex quadratic on a face, allowing dependent force constraints."""
    ids = list(active)
    h = q[np.ix_(ids, ids)]
    a = np.ones((1, len(ids)))
    if balanced:
        a = np.vstack((a, forces[ids, :2].T / 200))
    k = len(a)
    b = np.zeros(k)
    b[0] = 1
    # For a fixed contact list, stationary weights are Q^-1 A^T times
    # a multiplier satisfying A Q^-1 A^T lambda = b.
    x = np.linalg.solve(h, a.T)
    mult = np.linalg.lstsq(a @ x, b, rcond=1e-12)[0]
    small = x @ mult
    if np.max(np.abs(a @ small - b)) > 1e-10 or (small <= 1e-12).any():
        return None
    if np.max(np.abs(h @ small - a.T @ mult)) > 1e-7:
        raise ValueError("Wrong allocation multipliers")
    out = np.zeros(8)
    out[ids] = small
    return out


def predict(shares, matrix, forces):
    w = weights(shares)
    all_readings = matrix @ w
    net = w @ forces
    if (
        all_readings.shape != (8,)
        or net.shape != (3,)
        or not all(np.isfinite(x).all() for x in (all_readings, net))
    ):
        raise ValueError("Invalid prediction")
    return dict(
        shares=shares,
        deflection_mdeg=float(w @ all_readings),
        largest_mdeg=float(np.max(np.abs(all_readings))),
        readings_mdeg=all_readings.tolist(),
        net_pN=net.tolist(),
        magnitude_pN=float(np.linalg.norm(net)),
    )


def allocate(matrix, forces, balanced, reverse=False):
    """Global minimum over all faces with a given maximum contact count."""
    if (
        matrix.shape != (8, 8)
        or forces.shape != (8, 3)
        or not np.isfinite(matrix).all()
        or not np.isfinite(forces).all()
        or np.any(forces[:, 2] != 0)
    ):
        raise ValueError("Expected an in-plane force matrix")
    q = (matrix + matrix.T) / 2
    if np.min(np.linalg.eigvalsh(q)) <= 1e-8:
        raise ValueError("Expected positive definite response")
    solutions = []
    frontier = {}
    for n in range(1, 9):
        face = list(combinations(ANGLES, n))
        for active in reversed(face) if reverse else face:
            w = candidate(q, forces, active, balanced)
            if w is not None:
                solutions.append((float(w @ q @ w), n, active, w))
        if solutions:
            low = min(z[0] for z in solutions)
            _, _, which, selected = min(
                (z for z in solutions if z[0] <= low + 1e-9), key=lambda z: (z[1], z[2])
            )
            result = predict(fractions(selected), matrix, forces)
            if balanced and result["magnitude_pN"] > 1e-5:
                raise ValueError("Rounding broke force balance")
            frontier[str(n)] = dict(
                **result, active=list(which), feasible_stationary=len(solutions)
            )
        else:
            frontier[str(n)] = None
    return frontier


def solutions(matrix, forces, reverse=False):
    free = allocate(matrix, forces, False, reverse)
    balanced = allocate(matrix, forces, True, reverse)
    fixed = {}
    for name, where in BASE.items():
        shares = [COUNT // len(where) if k in where else 0 for k in ANGLES]
        fixed[name] = predict(shares, matrix, forces)
    for name, n in CHOSEN.items():
        record = balanced[str(n)]
        if record is None:
            raise ValueError("Missing force-balanced layout")
        fixed[name] = predict(record["shares"], matrix, forces)
    return dict(unconstrained=free, balanced=balanced, layouts=fixed)


def assemble(z, x, zero, changes, reverse=False):
    """Use an N by 3 array for each loaded state and subtract the same zero."""
    fields = unit(z, x)
    if set(changes) != {f"{j}.{load}" for j in ANGLES for load in rim_arcs.LOADS}:
        raise ValueError("Incomplete signed loads")
    forces = fields.sum(axis=1) * 10_000
    raw = {}
    items = list(changes.items())
    for label, (observed, y) in reversed(items) if reverse else items:
        j = int(label.split(".")[0])
        data = motion(fields, zero, y - zero, j)
        gear_states.close(data["readings_mdeg"][j], observed * CONVERT, 1e-7)
        raw[label] = data
    small, before = response(raw, 500)
    full, after = response(raw, 1000)
    return dict(
        components=raw,
        small=before,
        full=after,
        net_pN=forces.tolist(),
        maximum_amplitude_gap_mdeg=float(np.max(np.abs(full - small))),
        **solutions(small, forces, reverse),
    )


def projected(trial, points, reverse=False):
    if trial["study"] != "arcs" or trial["id"] not in BODIES:
        raise ValueError("Need all arcs of a registered follower")
    poses = {}
    zero = None
    count = 0
    for point in points:
        key = point.record["step"]
        if point.record["id"] != trial["id"]:
            raise ValueError("Different drawing")
        if key == "zero":
            z, x = gear_states.numbers_and_positions(point.rotor)
            zero = point.data[:, :3]
        elif not key.endswith(".off"):
            poses[key] = point.record["shift"], point.data[:, :3]
        count += 1
    if zero is None or len(poses) != 32 or count != 65:
        raise ValueError("Missing start, load or return")
    return assemble(z, x, zero, poses, reverse)


def from_tables(db):
    """Recover all three response predictions from a Rim Responses snapshot."""
    stock = rim_responses.e.sector_tables.Stock.read(db)
    return {
        q["id"]: projected(q, rim_responses.points(db, q, stock=stock))
        for q in rim_responses.trials(db, "arcs")
    }
