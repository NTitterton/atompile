"""Estimate where removing a carbon will hurt a free rim under four pairs of loads."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import body_response as v
from . import sectors


def via(n, direct, indirect):
    """For each second-neighbor spring find a carbon whose loss would sever it.

    A shared neighbor only matters if it is unique. The original H16 drawing
    has 36 second-neighbor pairs with two routes, all outside the edit zone.
    """
    if not len(direct) or not len(indirect):
        raise ValueError("Need both types of spring")
    edges = np.concatenate((direct, direct[:, ::-1]))
    a = sparse.coo_matrix((np.ones(len(edges), dtype=np.int8), edges.T), shape=(n, n)).tocsr()
    common = a[indirect[:, 0]].multiply(a[indirect[:, 1]]).tocsr()
    counts = np.diff(common.indptr)
    if (counts == 0).any():
        raise ValueError("No two-link path")
    out = np.full(len(indirect), -1, dtype=int)
    one = counts == 1
    out[one] = common.indices[common.indptr[:-1][one]]
    return out


def combinations(x, shifted=False):
    _, ports = sectors.loads(x, shifted)
    f = ports[:, :, 8:] if shifted else ports
    return (f[:, :, :4] + f[:, :, 4:]) / 2


@dataclass
class Network:
    x: np.ndarray
    first: np.ndarray
    second: np.ndarray
    links: np.ndarray
    sites: np.ndarray
    center: np.ndarray

    @classmethod
    def build(cls, part):
        sites, first, second = v.edges(part.atoms.numbers, part.bonds)
        xyz = part.atoms.xyz[sites]
        links = np.concatenate((first, second))
        center = np.full(len(links), -1, dtype=int)
        center[len(first) :] = via(len(sites), first, second)
        return cls(xyz, first, second, links, sites, center)

    def incident(self, j):
        if type(j) is not int or not 0 <= j < len(self.x):
            raise ValueError("Invalid carbon")
        return (self.links == j).any(1) | (self.center == j)

    def solve(self, *, shifted=False, weak=None, fraction=0.0):
        """Unit torques. Work equals force times displacement, twice the energy."""
        if not 0 <= fraction < 1 or (weak is None) != (fraction == 0):
            raise ValueError("Invalid perturbation")
        y = combinations(self.x, shifted)
        forces = y.reshape(-1, 4)
        free = np.repeat(v.radii(self.x) > v.INNER, 3)
        if forces[~free].any() or free.all() or not free.any():
            raise ValueError("Support mismatch")
        weights = np.r_[np.ones(len(self.first)), np.full(len(self.second), v.WEIGHT)]
        if weak is not None:
            weights[self.incident(weak)] *= 1 - fraction
        d = (sparse.diags(np.sqrt(weights)) @ v.rigidity(self.x, self.links)).tocsr()
        a = d[:, free]
        h = (a.T @ a).tocsc()
        try:
            solver = splu(
                h,
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
            pivots = solver.U.diagonal()
            if not np.isfinite(pivots).all() or pivots.min() < 1e-11:
                raise ValueError("Unrestrained mode")
            rhs = forces[free]
            u = solver.solve(rhs)
            u += solver.solve(rhs - a.T @ (a @ u))
        except RuntimeError as error:
            raise ValueError("Unrestrained mode") from error
        extension = a @ u
        grad = d.T @ extension
        work = rhs.T @ u
        total = np.where(free[:, None], forces, grad).reshape(y.shape)
        moments = np.cross(self.x[:, None, :], total.transpose(0, 2, 1)).sum(0)
        diagnostics = dict(
            free=grad[free] - rhs,
            force=total.sum(axis=0),
            moment=moments,
            reciprocal=work - work.T,
            work=extension.T @ extension - work,
        )
        if (np.diag(work) <= 1e-12).any() or any(
            not np.isfinite(q).all() or np.max(np.abs(q)) > 1e-9 for q in diagnostics.values()
        ):
            raise ValueError("Invalid spring solution")
        return np.diag(work).copy(), extension**2

    def influence(self, energy):
        """Derivative per carbon and axis if its dependent springs soften together."""
        if (
            energy.shape != (len(self.links), 4)
            or not np.isfinite(energy).all()
            or (energy < 0).any()
        ):
            raise ValueError("Invalid spring energies")
        middle = self.center >= 0
        indices = np.r_[self.links[:, 0], self.links[:, 1], self.center[middle]]
        contributions = np.vstack((energy, energy, energy[middle]))
        sites = np.column_stack(
            [np.bincount(indices, column, minlength=len(self.x)) for column in contributions.T]
        )
        expected = 2 * energy.sum(0) + energy[middle].sum(0)
        if not np.allclose(sites.sum(0), expected, atol=1e-13, rtol=1e-10):
            raise ValueError("Lost energy contribution")
        return sites


def field(body, cut=None):
    """Derivative of log of the eighth norm of the four compliances."""
    part = body.base if cut is None else cut.part
    network = Network.build(part)
    work, energy = network.solve()
    weights = (work / max(work)) ** 8
    weights /= weights.sum()
    scores = network.influence(energy) @ (weights / work)
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Invalid importance")
    original = network.sites if cut is None else cut.retained[network.sites]
    if not np.array_equal(body.xyz[original], network.x) or not (body.z[original] == 6).all():
        raise ValueError("Changed stock")
    out = np.full(len(body.z), -1.0)
    out[original] = scores * 10000
    return 1 / work, out[body.sites]
