"""Evaluate many chain exchanges on one carbon spring network.

Eliminate the detached and restored sites separately. Apply both signed
changes to the *same* equilibrium, including the coupling between them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import splu

from . import patches as p
from . import sectors

c = p.c


def axes(sites):
    return (3 * np.asarray(sites, dtype=np.int64)[:, None] + np.arange(3)).ravel()


def condense(chain, shared):
    """Remove the free local coordinates from ||chain u + shared x||²."""
    nr, nc = chain.shape
    if not nr >= nc > 0 or len(shared) != nr or not np.isfinite(shared).all():
        raise ValueError("Bad chain dimensions")
    q, r = np.linalg.qr(chain, mode="complete")
    if not np.isfinite(r).all() or np.min(np.abs(np.diag(r))) < 1e-7:
        raise ValueError("Unrestrained chain")
    return q[:, nc:].T @ shared


def step(reference, remove, fill, cross):
    """Compliance of a selected pair, using the parent Green function.

    Each update consists of the spring Gram matrix and extensions under
    each applied sector load. Add the positive update before subtracting
    the negative one. A removal need not be stable in isolation.
    """
    rr, r = remove
    aa, a = fill
    ca = linalg.cholesky(np.eye(len(aa)) + aa, lower=True, check_finite=False)
    stacked = linalg.solve_triangular(
        ca, np.column_stack((a, cross.T)), lower=True, check_finite=False
    )
    t, v = stacked[:, : a.shape[1]], stacked[:, a.shape[1] :]
    cr = linalg.cholesky(np.eye(len(rr)) - rr + v.T @ v, lower=True, check_finite=False)
    h = linalg.solve_triangular(cr, r - v.T @ t, lower=True, check_finite=False)
    cost = reference - np.sum(t * t, axis=0) + np.sum(h * h, axis=0)
    if not (np.isfinite(cost).all() and np.all(cost > 1e-12)):
        raise ValueError("Nonpositive compliance")
    return cost


@dataclass
class Patch:
    sites: np.ndarray
    op: np.ndarray

    def compress(self, green, fields, indices):
        ix = indices[self.sites]
        op = self.op
        gram = op @ green[np.ix_(ix, ix)] @ op.T
        return ix, (0.5 * (gram + gram.T), op @ fields[self.sites])


class Transfer:
    def __init__(self, ids):
        self.ids = np.array(ids, copy=True)
        gone, _ = p.absent(self.ids)
        _, body = c.stock()
        self.net = p.links()
        self.missing = self.net.availability(self.ids)
        carbon = (body.z == 6) & (~gone)
        self.free = carbon & (body.r > p.spring.INNER)
        self.keep = axes(np.flatnonzero(self.free))
        self.live = self.net.matrix[self.missing == 0][:, self.keep].tocsr()
        matrix = (self.live.T @ self.live).tocsc()
        self.solve = splu(
            matrix,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        if not np.min(self.solve.U.diagonal()) > 1e-11:
            raise ValueError("Unstable parent")
        _, load = sectors.loads(body.xyz[carbon])
        rhs = load[self.free[carbon]].reshape(len(self.keep), -1)
        u = self.solve.solve(rhs)
        u += self.solve.solve(rhs - self.live.T @ (self.live @ u))
        err = self.live.T @ (self.live @ u) - rhs
        if not np.max(np.abs(err)) < 1e-9:
            raise ValueError("Parent equilibrium")
        self.base = np.sum(rhs * u, axis=0)
        if not np.all(self.base > 1e-12):
            raise ValueError("Parent compliance")
        self.response = np.zeros((len(body.z) * 3, rhs.shape[1]))
        self.response[self.keep] = u

    def local(self, path, links):
        """Keep fixed hub displacements at zero in both structures."""
        if not len(links):
            raise ValueError("Empty change")
        sites = np.unique(self.net.links[links])
        moved = axes(path)
        shared = axes(sites[self.free[sites] & (~np.isin(sites, path))])
        a = self.net.matrix[links]
        op = condense(a[:, moved].toarray(), a[:, shared].toarray())
        return Patch(shared, op)

    def patches(self, moves):
        """Do not activate any second neighbor spring needing a removed site."""
        cuts = {}
        added = {}
        out = []
        for mv in moves:
            if mv.remove not in cuts:
                r, _ = self.net.terms(mv.remove)
                lost = r[self.missing[r] == 0]
                cuts[mv.remove] = (self.local(mv.remove, lost), r)
            if mv.fill not in added:
                g, n = self.net.terms(mv.fill)
                added[mv.fill] = g[self.missing[g] == n]
        changed = {}
        for mv in moves:
            loss, covered = cuts[mv.remove]
            new = added[mv.fill]
            blocked = np.intersect1d(new, covered, assume_unique=True)
            key = (mv.fill, tuple(blocked))
            if key not in changed:
                gain = np.setdiff1d(new, blocked, assume_unique=True)
                changed[key] = self.local(mv.fill, gain)
            out.append((loss, changed[key]))
        return out

    def green(self, active, width):
        loc = np.searchsorted(self.keep, active)
        if len(active) > 6200 or not np.array_equal(self.keep[loc], active):
            raise ValueError("Unexpected footprint")
        size = len(loc)
        answer = np.empty((size, size))
        for begin in range(0, size, width):
            idx = loc[begin : begin + width]
            rhs = np.zeros((len(self.keep), len(idx)), order="F")
            rhs[idx, np.arange(len(idx))] = 1.0
            # A soft mode can magnify roundoff in forming A.T @ A. Apply
            # the unassembled springs to refine the inverse columns too.
            response = self.solve.solve(rhs)
            residual = rhs - self.live.T @ (self.live @ response)
            response += self.solve.solve(residual)
            answer[:, begin : begin + len(idx)] = response[loc]
        skew = float(np.max(np.abs(answer - answer.T)) / np.max(np.abs(answer)))
        if not np.isfinite(skew) or skew > 1e-7:
            raise ValueError("Asymmetric response")
        return 0.5 * (answer + answer.T), skew

    def paired(self, moves, *, width=32):
        if (
            not moves
            or len(moves) != len(set(moves))
            or not set(moves).issubset(p.choices(self.ids))
            or type(width) is not int
            or not 1 <= width <= 128
        ):
            raise ValueError("Invalid exchange inventory")
        pairs = self.patches(moves)
        pieces = {id(x): x for pair in pairs for x in pair}
        active = np.unique(np.concatenate([pt.sites for pt in pieces.values()]))
        green, skew = self.green(active, width)
        rows = np.full(len(self.response), -1, int)
        rows[active] = np.arange(len(active))
        work = {k: pt.compress(green, self.response, rows) for k, pt in pieces.items()}
        answers = []
        for cut, fill in pairs:
            x, r = work[id(cut)]
            y, a = work[id(fill)]
            cross = cut.op @ green[np.ix_(x, y)] @ fill.op.T
            answers.append(step(self.base, r, a, cross))
        return 1 / np.array(answers), dict(
            dof=len(self.keep), selected=len(active), blocks=len(pieces), skew=skew
        )
