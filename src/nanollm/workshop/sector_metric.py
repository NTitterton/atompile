"""A preconditioner for a saturated free-rim system.

The two radial edge sets follow the input geometry and include hydrogens.
A small isotropic term regularizes near hinges. Neither term supplies
energy or forces to the physical test.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from nanollm.gears import stationary

from .body_response import rigidity


def shell(z, edges):
    n = len(z)
    if (
        edges.ndim != 2
        or edges.shape[1] != 2
        or edges.dtype.kind not in "iu"
        or not len(edges)
        or edges.min() < 0
        or edges.max() >= n
    ):
        raise ValueError("Bad bond graph")
    u, v = edges.T
    adjacency = sparse.coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)).tocsr()
    adjacency += adjacency.T
    if (
        z.ndim != 1
        or not np.isin(z, [1, 6]).all()
        or np.max(adjacency.data) != 1
        or adjacency.diagonal().any()
        or not np.array_equal(adjacency.getnnz(axis=1), np.where(z == 1, 1, 4))
        or sparse.csgraph.connected_components(adjacency, directed=False, return_labels=False) != 1
    ):
        raise ValueError("Expected a connected, saturated carbon gear")
    outer = (adjacency @ adjacency).astype(bool).astype(float)
    outer.setdiag(0)
    outer -= outer.multiply(adjacency)
    outer.eliminate_zeros()
    a, b = sparse.triu(outer, k=1).nonzero()
    order = np.lexsort((b, a))
    return np.column_stack((a[order], b[order]))


def matrix(frame):
    xyz = frame.x
    other = shell(frame.z, frame.bonds)
    first = rigidity(xyz, frame.bonds)
    second = rigidity(xyz, other)
    mobile = np.repeat(~frame.hub, 3)
    a = first[:, mobile]
    b = second[:, mobile]
    isotropic = stationary.springs(xyz, frame.bonds, [], frame.hub)
    return (28 * (a.T @ a) + 4 * (b.T @ b) + 0.01 * isotropic).tocsc()


def metric(frame):
    return stationary.Transform(matrix(frame))
