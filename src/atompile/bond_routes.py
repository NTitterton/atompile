"""Verify disjoint carbon routes and matching cuts without a flow solver."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .gear_states import numbers_and_positions


@dataclass(frozen=True)
class Graph:
    hub: frozenset[int]
    rim: frozenset[int]
    edges: frozenset[tuple[int, int]]


def network(rotor, bonds):
    """H16 before relaxation. Keep carbon sites up to 36 Å from the shaft."""
    z, x = numbers_and_positions(rotor)
    links = np.asarray(bonds)
    if (
        links.ndim != 2
        or links.shape[1] != 2
        or not len(links)
        or links.dtype.kind not in "iu"
        or links.min() < 0
        or links.max() >= len(x)
    ):
        raise ValueError("Bad bond table")
    a, b = np.sort(links, axis=1).T
    if (a == b).any() or len(set(zip(a.tolist(), b.tolist(), strict=True))) != len(a):
        raise ValueError("Repeated bond or loop")
    if (
        not np.array_equal(
            np.bincount(links.astype(int).ravel(), minlength=len(z)), np.where(z == 1, 1, 4)
        )
        or ((z[a] == 1) & (z[b] == 1)).any()
    ):
        raise ValueError("Expected fully capped carbons")
    r = np.hypot(x[:, 0], x[:, 1])
    use = (r <= 36) & (z == 6)
    rows = use[a] & use[b]
    hub = frozenset(np.flatnonzero(use & (r <= 10)).tolist())
    rim = frozenset(np.flatnonzero(use & (r >= 32)).tolist())
    if not hub or not rim:
        raise ValueError("Empty hub or rim")
    return Graph(hub, rim, frozenset(zip(a[rows].tolist(), b[rows].tolist(), strict=True)))


def edges(path):
    return [tuple(sorted(pair)) for pair in zip(path[:-1], path[1:], strict=True)]


def verify(graph, kind, certificate):
    """Paths give a lower bound. A separating cut of that size gives an upper bound.

    For 'sites', paths cannot share any carbon, including the first or last.
    For 'bonds', paths may share vertices but never the same physical bond.
    """
    by_site = kind == "sites"
    if not by_site and kind != "bonds":
        raise ValueError("Unknown resource")
    n = certificate["count"]
    paths = certificate["paths"]
    cut = certificate["cut"]
    if (
        type(n) is not int
        or n < 0
        or not isinstance(paths, list)
        or not isinstance(cut, list)
        or len(paths) != n
        or len(cut) != n
    ):
        raise ValueError("Unequal bounds")
    used = set()
    for path in paths:
        if (
            not isinstance(path, list)
            or len(path) < 2
            or any(type(u) is not int for u in path)
            or path[0] not in graph.hub
            or path[-1] not in graph.rim
            or len(set(path)) != len(path)
        ):
            raise ValueError("Bad path")
        bonds = edges(path)
        if not graph.edges.issuperset(bonds):
            raise ValueError("Path uses a missing bond")
        capacity = path if by_site else bonds
        if not used.isdisjoint(capacity):
            raise ValueError("Paths share a resource")
        used.update(capacity)
    if by_site:
        if any(type(i) is not int for i in cut):
            raise ValueError("Invalid site")
        removed = set(cut)
    else:
        if any(
            not isinstance(edge, list) or len(edge) != 2 or any(type(i) is not int for i in edge)
            for edge in cut
        ):
            raise ValueError("Invalid bond")
        removed = set(map(tuple, cut))
    if len(removed) != n or not removed <= used:
        raise ValueError("Bad cut")
    # Flood fill, independently of the algorithm that generated the paths.
    banned = removed if by_site else set()
    keep = defaultdict(list)
    for i, j in graph.edges:
        if i in banned or j in banned or (i, j) in removed:
            continue
        keep[i].append(j)
        keep[j].append(i)
    visited = set(graph.hub) - banned
    queue = list(visited)
    for u in queue:
        for v in keep[u]:
            if v not in visited:
                visited.add(v)
                queue.append(v)
    if not graph.rim.isdisjoint(visited):
        raise ValueError("Cut leaves an open path")
    return n
