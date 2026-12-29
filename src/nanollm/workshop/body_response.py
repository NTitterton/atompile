"""Screen small twists of an H16 body using an uncalibrated central-force network.

First and second neighbors here are defined by carbon connectivity, not distance.
Use named clamps only to compare rankings. These springs are not a force field.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .body_cuts import radii

INNER = 10.0
OUTER = 40.0
WEIGHT = 0.25


def edges(z, bonds):
    """Drop hydrogen and return unique unordered carbon edges at distance 1 or 2."""
    z = np.asarray(z)
    bonds = np.asarray(bonds)
    if (
        z.ndim != 1
        or not len(z)
        or z.dtype.kind not in "iu"
        or not np.isin(z, (6, 1)).all()
        or bonds.ndim != 2
        or bonds.shape[1] != 2
        or not len(bonds)
        or bonds.dtype.kind not in "iu"
        or bonds.min() < 0
        or bonds.max() >= len(z)
    ):
        raise ValueError("Bad graph dimensions")
    a, b = np.sort(bonds, axis=1).T
    if (a == b).any() or len(np.unique(a.astype(np.int64) * len(z) + b)) != len(a):
        raise ValueError("Repeated or self edge")
    sites = np.flatnonzero(z == 6)
    contact = (z[a] == 6) & (z[b] == 6)
    if not contact.any():
        raise ValueError("No carbon links")
    adjacency = sparse.coo_matrix(
        (np.ones(int(contact.sum())), (a[contact], b[contact])), shape=(len(z), len(z))
    ).tocsr()
    adjacency = (adjacency + adjacency.T)[sites, :][:, sites].tocsr()
    if sparse.csgraph.connected_components(adjacency, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected carbon graph")
    far = (adjacency @ adjacency).astype(bool).astype(np.int8)
    far.setdiag(0)
    far = far - far.multiply(adjacency)
    far.eliminate_zeros()

    def upper(g):
        i, j = sparse.triu(g, 1).nonzero()
        return np.column_stack((i, j))[np.lexsort((j, i))]

    return sites, upper(adjacency), upper(far)


def rigidity(x, links):
    """Map displacements to signed first-order changes in each edge length."""
    if (
        links.ndim != 2
        or links.shape[1] != 2
        or not len(links)
        or links.dtype.kind not in "iu"
        or links.min() < 0
        or links.max() >= len(x)
    ):
        raise ValueError("Bad link array")
    # Index arithmetic below needs to fit all three Cartesian components.
    links = links.astype(np.int64, copy=False)
    i, j = links.T
    pairs = np.minimum(i, j) * len(x) + np.maximum(i, j)
    if len(np.unique(pairs)) != len(pairs):
        raise ValueError("Repeated link")
    delta = x[i] - x[j]
    lengths = np.linalg.norm(delta, axis=1)
    if not np.isfinite(lengths).all() or not (lengths > 1.0e-9).all():
        raise ValueError("Degenerate link")
    unit = delta / lengths[:, None]
    cols = 3 * links[:, :, None] + np.arange(3)
    a = np.column_stack((unit, -unit))
    rows = np.repeat(np.arange(len(links)), 6)
    return sparse.coo_matrix(
        (a.ravel(), (rows, cols.ravel())), shape=(len(links), 3 * len(x))
    ).tocsr()


def modes(x):
    result = np.zeros_like(x, dtype=float)
    result[:, 0] = -x[:, 1]
    result[:, 1] = x[:, 0]
    return result


def response(x, first, second, hub, rim, weight=WEIGHT):
    """Minimize the sum of weighted squared extensions for an infinitesimal twist.

    Return the coefficient of the angle-squared term before the factor of 1/2.
    Every value in 'shift' is a derivative at zero, in angstrom per radian.
    """
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or not np.isfinite(x).all()
        or type(weight) not in (int, float)
        or not math.isfinite(weight)
        or not 0 < weight <= 1
        or hub.shape != rim.shape
        or hub.shape != (len(x),)
        or any(m.dtype.kind != "b" for m in (hub, rim))
        or not hub.any()
        or not rim.any()
        or (hub & rim).any()
    ):
        raise ValueError("Invalid clamps, geometry or weight")
    free = ~(hub | rim)
    if not free.any():
        raise ValueError("Expected a free body")
    operator = rigidity(x, np.vstack((first, second)))
    k = np.r_[np.ones(len(first)), np.full(len(second), weight)]
    tangent = modes(x)
    fixed = np.where(rim[:, None], tangent, 0.0)
    mobile = np.repeat(free, 3)
    moving = operator[:, mobile]
    matrix = moving.T @ sparse.diags(k) @ moving
    rhs = -moving.T @ (k * (operator @ fixed.ravel()))
    try:
        solve = splu(
            matrix.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
    except RuntimeError as exc:
        raise ValueError("Unrestrained mode") from exc
    diag = solve.U.diagonal()
    if np.min(diag) < 1.0e-11:
        raise ValueError("Unrestrained mode")
    shift = fixed.copy()
    shift[free] = solve.solve(rhs).reshape(-1, 3)
    extension = operator @ shift.ravel()
    grad = (operator.T @ (k * extension)).reshape(-1, 3)
    stiffness = float(np.sum(k * extension**2))
    end = float(np.sum(grad[rim] * tangent[rim]))
    start = float(np.sum(grad[hub] * tangent[hub]))
    residual = float(np.linalg.norm(grad[free]))
    error = max(abs(start + stiffness), abs(end - stiffness))
    if (
        not np.isfinite([stiffness, start, end, residual]).all()
        or round(stiffness, 7) <= 0
        or residual > 1e-8
        or error > max(1.0e-9, 1.0e-9 * stiffness)
    ):
        raise ValueError("Unbalanced linear solution")
    return dict(
        score_A2=round(stiffness, 7),
        direct=len(first),
        second=len(second),
        free_carbons=int(free.sum()),
        first_share=round(float(np.sum(extension[: len(first)] ** 2)) / stiffness, 8),
    ), shift


def screen(rotor, weight=WEIGHT):
    sites, first, second = edges(rotor.atoms.numbers, rotor.bonds)
    xyz = rotor.atoms.xyz[sites]
    r = radii(xyz)
    return response(xyz, first, second, r <= INNER, r >= OUTER, weight=weight)[0]
