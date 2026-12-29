"""Validate certificates on tiny carbon graphs independently of the solver."""

from __future__ import annotations

from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest

from atompile import bond_routes as m
from nanollm.workshop import bond_routes as s


def graph(edges):
    return m.Graph(frozenset([0, 1]), frozenset([4, 5]), frozenset(edges))


def test_two_routes():
    g = graph([(0, 2), (1, 2), (2, 4), (2, 5)])
    assert s.solve(g, "bonds")["count"] == 2
    assert s.solve(g, "sites")["count"] == 1
    cert = dict(paths=[[0, 2, 4], [1, 2, 5]], cut=[[0, 2], [1, 2]], count=2)
    assert m.verify(g, "bonds", cert) == 2
    with pytest.raises(ValueError, match="share"):
        m.verify(g, "sites", dict(cert, cut=[0, 1]))
    bad = deepcopy(cert)
    bad["cut"][1] = [2, 5]
    with pytest.raises(ValueError, match="open"):
        m.verify(g, "bonds", bad)
    for path in ([0, 2, 2, 4], [1, 2, 4], [0, 3, 4], [4, 2, 0], [False, 2, 4], [1, 2, 5]):
        bad = deepcopy(cert)
        bad["paths"][0] = path
        with pytest.raises(ValueError):
            m.verify(g, "bonds", bad)
    for cut in (
        [[2, 4], [2, 4]],
        [[2, 4], [1, 3]],
        [[2, 4], [True, 2]],
        [[2, 4]],
        [[2, 4], [3]],
        [[2, 4], 1],
    ):
        with pytest.raises(ValueError):
            m.verify(g, "bonds", dict(cert, cut=cut))
    for kind in ("sites", "bonds"):
        assert s.solve(graph([]), kind) == dict(paths=[], count=0, cut=[])


def brute(g, kind):
    resources = sorted(g.edges) if kind == "bonds" else list(range(6))
    for n in range(len(resources) + 1):
        for gone in combinations(resources, n):
            seen = set(g.hub) - set(gone)
            for _ in range(6):
                for a, b in g.edges:
                    if (a, b) in gone or a in gone or b in gone:
                        continue
                    if a in seen or b in seen:
                        seen.update((a, b))
            if g.rim.isdisjoint(seen):
                return n


def test_random():
    rng = np.random.default_rng(57)
    for _ in range(36):
        g = graph([edge for edge in combinations(range(6), 2) if rng.random() < 0.36])
        for resource in ["sites", "bonds"]:
            assert s.solve(g, resource)["count"] == brute(g, resource)


def test_atom_numbers():
    x = dict(
        atomic_numbers=[6, 6, 1, 1, 1, 1, 1, 1],
        positions_angstrom=[[0, 0, 0], [32, 0, 0]] + [[0, 1, 0]] * 6,
    )
    b = [[0, 1], [0, 2], [0, 3], [4, 0], [5, 1], [6, 1], [7, 1]]
    g = m.network(x, b)
    assert g.hub == {0} and g.rim == {1} and g.edges == {(0, 1)}
    for bad in (b[:-1], b + [[0, 0]], b + [[1, 0]], b + [[100, 1]], b + [[1.0, 3.0]], b + [[2, 4]]):
        with pytest.raises(ValueError):
            m.network(x, bad)
