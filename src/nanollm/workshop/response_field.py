"""Predict each exchange from the current wheel under four independent unit loads.

Relax the restored path and a neighborhood of both chains. The exact spring
score comes from a separate solve on the entire rebuilt drawing.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse.linalg import splu

from atompile import four_cuts as rule

from . import load_paths as loads
from . import patches as patch


def displacements(ids, expected):
    """Solve in original carbon numbering and check against the recorded rebuilt network."""
    _, body = patch.c.stock()
    links = patch.links()
    absent, _ = patch.absent(ids)
    present = (body.z == 6) & ~absent
    r = patch.c.radii(body.xyz)
    free = np.repeat(present & (r > loads.v.INNER), 3)
    rhs = np.zeros((len(body.z), 3, 4))
    rhs[present] = loads.combinations(body.xyz[present])
    rhs = rhs.reshape(-1, 4)
    if rhs[~free].any() or rhs.reshape(-1, 3, 4)[body.allowed].any():
        raise ValueError("Load inside the editable area or on a fixed site")
    missing = links.availability(ids)
    matrix = links.matrix[missing == 0][:, free].tocsr()
    h = (matrix.T @ matrix).tocsc()
    solver = splu(
        h, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
    )
    if not np.isfinite(solver.U.diagonal()).all() or solver.U.diagonal().min() < 1e-11:
        raise ValueError("Unrestrained parent")
    u = solver.solve(rhs[free])
    u += solver.solve(rhs[free] - matrix.T @ (matrix @ u))
    full = np.zeros_like(rhs)
    full[free] = u
    ext = links.matrix @ full
    response = rhs[free].T @ u
    work = response.diagonal().copy()
    if (
        not np.isfinite(full).all()
        or not np.isfinite(ext).all()
        or np.any(work <= 0)
        or np.max(np.abs(matrix.T @ (matrix @ u) - rhs[free])) > 1e-9
        or np.max(np.abs(response - response.T)) > 1e-9
        or np.max(np.abs(ext[missing == 0].T @ ext[missing == 0] - response)) > 1e-9
        or np.shape(expected) != (4,)
        or not np.allclose(1 / work, expected, rtol=0, atol=8e-9)
    ):
        raise ValueError("Wrong response field")
    return work, missing, ext


@dataclass(frozen=True)
class Estimate:
    margin: int
    lower: tuple[float, ...]


def relax(links, gap, active, extension):
    columns = (3 * np.asarray(gap)[:, None] + np.arange(3)).ravel()
    matrix = links.matrix[active][:, columns].toarray()
    initial = extension[active]
    displacement = np.linalg.lstsq(matrix, -initial, rcond=None)[0]
    residual = initial + matrix @ displacement
    if not np.isfinite(residual).all() or np.max(abs(matrix.T @ residual)) > 1e-10:
        raise ValueError("Unbalanced restoration")
    return np.sum(residual**2, axis=0)


@lru_cache(maxsize=1)
def movable():
    # Sites outside the carving window can still relax. Do not move the
    # hub or any site with an applied rim force in the local approximation.
    _, body = patch.c.stock()
    links = patch.links()
    keep = (body.z == 6) & (body.r > loads.v.INNER) & (body.r < loads.v.OUTER)
    extra = {int(i): [] for i in np.flatnonzero(keep & ~body.allowed)}
    for j, pair in enumerate(links.links.tolist()):
        for i in pair:
            if i in extra:
                extra[i].append(j)
    return keep, {k: np.array(v, dtype=int) for k, v in extra.items()}


def neighborhood(sites, radius, *, outside=False):
    if type(radius) is not int or not 0 <= radius <= 10:
        raise ValueError("Choose zero to ten carbon bond shells")
    graph = patch.graph()
    _, body = patch.c.stock()
    adjacent = set(sites)
    for _ in range(radius):
        adjacent |= {j for i in adjacent for j in graph[i]}
    allowed = movable()[0] if outside else body.allowed
    return tuple(sorted(i for i in adjacent if allowed[i]))


def local(links, missing, extension, work, erased, move, radius, *, outside=False):
    """Minimize the changed squared extensions on a patch with a fixed boundary."""
    zone = neighborhood((*move.remove, *move.fill), radius, outside=outside)
    live = [i for i in zone if i in move.fill or (i not in erased and i not in move.remove)]
    # Include every spring with an endpoint or unique intermediate carbon in the patch.
    if outside:
        extra = movable()[1]
        edges = np.unique(
            np.concatenate([extra[i] if i in extra else links.by_site[i] for i in zone])
        )
    else:
        edges = links.terms(zone)[0]
    before = missing[edges]
    after = before.copy()
    for handle, delta in ((move.remove, 1), (move.fill, -1)):
        terms, count = links.terms(handle)
        idx = np.searchsorted(edges, terms)
        if not np.array_equal(edges[idx], terms):
            raise ValueError("Missing patch term")
        after[idx] += delta * count
    if (after < 0).any():
        raise ValueError("Cannot restore an occupied site")
    active = edges[after == 0]
    cols = (3 * np.array(live, dtype=int)[:, None] + np.arange(3)).ravel()
    local_matrix = links.matrix[active][:, cols].tocsc()
    initial = extension[active]
    rhs = -(local_matrix.T @ initial)
    hessian = (local_matrix.T @ local_matrix).tocsc()
    try:
        solver = splu(
            hessian,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        pivots = solver.U.diagonal()
        if not np.isfinite(pivots).all() or pivots.min() < 1e-11:
            raise RuntimeError("Nearly singular patch")
        disp = solver.solve(rhs)
    except RuntimeError:
        disp = np.linalg.lstsq(local_matrix.toarray(), -initial, rcond=None)[0]
    residual = initial + local_matrix @ disp
    if not np.isfinite(residual).all() or np.max(abs(local_matrix.T @ residual)) > 1e-10:
        raise ValueError("Unbalanced local displacement")
    previous = np.sum(extension[edges[before == 0]] ** 2, axis=0)
    return work + previous - np.sum(residual**2, axis=0)


def estimate(ids, expected, features, moves, *, radius=0, outside=False):
    """Return a lower bound on work and the margin obtained from this approximation."""
    work, missing, extension = displacements(ids, expected)
    links = patch.links()
    angles = features["angles_mdeg"]
    stiffness = np.array(features["k_A2"])
    if stiffness.shape != (4,) or (stiffness <= 0).any():
        raise ValueError("Bad reference response")
    scales = (
        np.array(
            [
                [angles[rule.service.key(pair, sign)] for sign in rule.service.SIGNS]
                for pair in rule.service.PAIRS
            ]
        )
        * stiffness[:, None]
    )

    @lru_cache(maxsize=1024)
    def lost(chain):
        relevant, _ = links.terms(chain)
        return frozenset(relevant.tolist()), np.sum(
            extension[relevant[missing[relevant] == 0]] ** 2, axis=0
        )

    @lru_cache(maxsize=1024)
    def introduced(gap):
        relevant, count = links.terms(gap)
        return tuple(relevant[missing[relevant] == count].tolist())

    @lru_cache(maxsize=4096)
    def gain(gap, terms):
        return relax(links, gap, np.array(terms, dtype=int), extension)

    output = {}
    erased = frozenset(ids)
    for move in moves:
        broken, loss = lost(move.remove)
        # A new second-neighbor spring can still depend on a removed site.
        active = tuple(i for i in introduced(move.fill) if i not in broken)
        bound = work + loss - gain(move.fill, active)
        if radius:
            relaxed = local(links, missing, extension, work, erased, move, radius, outside=outside)
            if np.any(relaxed < bound - 1e-12):
                raise ValueError("Local relaxation weakened the bound")
            bound = relaxed
        if not np.isfinite(bound).all():
            raise ValueError("Nonfinite compliance estimate")
        projected = scales * np.maximum(0, bound)[:, None]
        worst = float(np.minimum(projected - 20, 40 - projected).min())
        output[move] = Estimate(round(rule.SCALE * worst), tuple(float(x) for x in bound))
    if len(output) != len(moves):
        raise ValueError("Duplicate exchange")
    return output
