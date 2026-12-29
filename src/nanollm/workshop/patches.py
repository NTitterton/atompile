"""Reversible, composition-preserving exchanges on the H16 carbon lattice.

Each member of a chain has one carbon neighbor in the retained material
outside the chain. Its own bonds form a path with no chords. Removing n
sites therefore costs n carbon atoms, 2n-1 C-C links and two hydrogens
after capping. Restoring another chain of the same length cancels all three.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import body_cuts as c
from . import body_limit as caps
from . import body_response as spring

MAX_CHAIN = 10


@lru_cache(maxsize=1)
def graph():
    _, body = c.stock()
    links = [[] for _ in range(len(body.z))]
    for i, j in zip(body.u.tolist(), body.v.tolist(), strict=True):
        links[i].append(j)
    return tuple(tuple(sorted(li)) for li in links)


def absent(ids):
    _, body = c.stock()
    x = np.asarray(ids)
    if (
        x.ndim != 1
        or x.dtype.kind not in "iu"
        or (
            len(x)
            and not (
                x.min() >= 0
                and x.max() < len(body.z)
                and np.all(x[1:] > x[:-1])
                and body.allowed[x].all()
            )
        )
    ):
        raise ValueError("Expected sorted editable carbon indices")
    gone = np.zeros(len(body.z), bool)
    gone[x] = True
    degree = np.bincount(body.u[~gone[body.v]], minlength=len(gone))
    if np.any(degree[gone] > 1) or np.any(degree[(body.z == 6) & ~gone] < 2):
        raise ValueError("Unexpected cut boundary")
    return gone, degree


def openings(ids):
    """Find isolated paths along the exposed deletion boundary.

    Filling half a connected component would leave a deleted neighbor facing
    two caps. Also reject any deeper missing site touched twice by this path.
    """
    _, body = c.stock()
    gone, degree = absent(ids)
    adj = graph()
    seen = set()
    border = body.allowed & gone & (degree == 1)
    paths = []
    for i in np.flatnonzero(border).tolist():
        if i in seen:
            continue
        group = [i]
        seen.add(i)
        touched = []
        degrees = []
        for site in group:
            count = 0
            for j in adj[site]:
                if not gone[j]:
                    continue
                if not border[j]:
                    touched.append(j)
                    continue
                count += 1
                if j not in seen:
                    seen.add(j)
                    group.append(j)
            degrees.append(count)
        if (
            2 <= len(group) <= MAX_CHAIN
            and len(set(touched)) == len(touched)
            and sorted(degrees) == [1, 1] + [2] * (len(group) - 2)
        ):
            paths.append(tuple(sorted(group)))
    return sorted(paths)


def removable(ids):
    """Enumerate chordless paths with two degree-two ends and degree-three interiors."""
    _, body = c.stock()
    gone, degree = absent(ids)
    adj = graph()
    ends = body.allowed & (~gone) & (degree == 2)
    middle = body.allowed & (~gone) & (degree == 3)
    paths = []

    def visit(path):
        for j in adj[path[-1]]:
            if j in path or any(i in path[:-1] for i in adj[j]):
                continue
            if ends[j] and j > path[0]:
                new = path + (j,)
                touched = Counter(g for f in new for g in adj[f] if not gone[g] and g not in new)
                if all(degree[g] - amount >= 2 for g, amount in touched.items()):
                    paths.append(tuple(sorted(new)))
            if middle[j] and len(path) < MAX_CHAIN - 1:
                visit((*path, j))

    for i in np.flatnonzero(ends).tolist():
        visit((i,))
    return sorted(paths)


@dataclass(frozen=True, order=True)
class Exchange:
    remove: tuple[int, ...]
    fill: tuple[int, ...]

    def reversed(self):
        return Exchange(self.fill, self.remove)

    def indices(self, ids):
        current = set(ids)
        if (
            len(self.remove) != len(self.fill)
            or not 2 <= len(self.remove) <= MAX_CHAIN
            or set(self.remove) & current
            or not set(self.fill) <= current
            or any(tuple(sorted(set(x))) != x for x in (self.remove, self.fill))
        ):
            raise ValueError("Invalid exchange endpoints")
        return np.array(sorted(current.difference(self.fill).union(self.remove)), dtype=int)


def choices(ids):
    """Candidate exchanges. Balance, connectivity and cap clearance still need checking."""
    adj = graph()
    pool = defaultdict(list)
    for path in openings(ids):
        pool[len(path)].append(path)
    result = []
    for path in removable(ids):
        neighbors = {j for i in path for j in adj[i]}
        for gap in pool[len(path)]:
            if neighbors.isdisjoint(gap):
                result.append(Exchange(path, gap))
    if result != sorted(set(result)):
        raise ValueError("Nonunique paths")
    return result


def composition(rotor):
    z = rotor.atoms.numbers
    u, v = rotor.bonds.T
    return int((z == 6).sum()), int((z == 1).sum()), int(((z[u] == 6) & (z[v] == 6)).sum())


def realize(ids, move):
    if move not in choices(ids):
        raise ValueError("Not a permitted chain pair")
    _, body = c.stock()
    original = body.build(ids)
    new = move.indices(ids)
    variant = body.build(new)
    if (
        composition(original.part) != composition(variant.part)
        or move.reversed() not in choices(new)
        or not np.array_equal(move.reversed().indices(new), ids)
    ):
        raise ValueError("Cannot reverse the edit")
    return new, variant


class Links:
    """Every full-lattice spring with the sites it requires to exist."""

    def __init__(self):
        _, body = c.stock()
        st = caps.stock()
        sites = np.flatnonzero(body.z == 6)
        adj = graph()
        self.links = sites[st.edges]
        for i, j in sites[st.second[st.mid < 0]]:
            if any(body.allowed[s] for s in set(adj[i]).intersection(adj[j])):
                raise ValueError("Editable center of multiple paths")
        self.matrix = spring.rigidity(body.xyz, self.links)
        n = len(st.first)
        self.matrix.data *= np.repeat(np.r_[np.ones(n), np.full(len(st.second), 0.5)], 6)
        a, b = caps.incidence(st)
        self.editable = sites[st.free[a]]
        self.target = b
        groups = defaultdict(list)
        for i, j in zip(self.editable.tolist(), b.tolist(), strict=True):
            groups[i].append(j)
        self.by_site = {k: np.array(v, int) for k, v in groups.items()}
        if self.matrix.shape != (len(self.links), 3 * len(body.z)):
            raise ValueError("Changed network")

    def availability(self, ids):
        gone, _ = absent(ids)
        return np.bincount(self.target[gone[self.editable]], minlength=len(self.links))

    def terms(self, chain):
        return np.unique(np.concatenate([self.by_site[k] for k in chain]), return_counts=True)


@lru_cache(maxsize=1)
def links():
    return Links()


def extension(cut):
    """Embed the parent displacement in the original carbon numbering."""
    _, body = c.stock()
    part = cut.part
    n, first, second = spring.edges(part.atoms.numbers, part.bonds)
    x = part.atoms.xyz[n]
    r = c.radii(x)
    stats, v = spring.response(x, first, second, r <= spring.INNER, r >= spring.OUTER)
    u = np.zeros_like(body.xyz)
    if not np.array_equal(body.xyz[cut.retained[n]], x):
        raise ValueError("Wrong carbon mapping")
    u[cut.retained[n]] = v
    return stats, links().matrix @ u.ravel()


@dataclass
class Margins:
    score: float
    loss: dict
    gain: dict

    def delta(self, move):
        return self.gain[move.fill] - self.loss[move.remove]


def estimate(ids, moves):
    """Freeze the parent displacements. Solve only the restored chain.

    Removing a chain subtracts each affected live spring once. Restoring a
    chain adds springs and its own free coordinates. Minimize the additional
    energy over those coordinates, keeping all the others fixed. Dropping
    the deleted sites can only remove more terms. This gives an optimistic
    estimate of the change. Re-equilibrate the actual body for a score.
    """
    net = links()
    _, body = c.stock()
    cut = body.build(ids)
    stats, du = extension(cut)
    missing = net.availability(ids)
    if not (
        math.isclose(
            float(np.sum(du[missing == 0] ** 2)), stats["score_A2"], rel_tol=1e-9, abs_tol=1e-7
        )
        and int((missing == 0).sum()) == stats["direct"] + stats["second"]
    ):
        raise ValueError("Wrong link inventory")
    lost = {}
    added = {}
    for path in sorted({e.remove for e in moves}):
        ix, _ = net.terms(path)
        lost[path] = float(np.sum(du[ix[missing[ix] == 0]] ** 2))
    for gap in sorted({e.fill for e in moves}):
        ix, count = net.terms(gap)
        active = ix[missing[ix] == count]
        cols = (3 * np.array(gap)[:, None] + np.arange(3)).ravel()
        matrix = net.matrix[active][:, cols].toarray()
        initial = du[active]
        change = np.linalg.lstsq(matrix, -initial, rcond=None)[0]
        added[gap] = float(np.sum((initial + matrix @ change) ** 2))
    if not all(np.isfinite(v) for v in (*lost.values(), *added.values())):
        raise ValueError("Non-finite estimate")
    return Margins(stats["score_A2"], lost, added)
