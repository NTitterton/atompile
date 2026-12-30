"""Exact invariance of the physical choice under three presentations."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import single_chains as s


def diagram():
    parent = "7" * 64
    order = [
        [-1, [0, 1], 359, 275, -26, 1],
        [-1, [0, 2], 1, 275, -26, 1],
        [1, [5, 6], 120, 191, 22, 7],
    ]
    chains = sorted(order, key=lambda c: s.a.order(parent, c[0], c[1]))
    a, b, c = [chains.index(x) for x in order]
    return dict(id="parent", parent=parent, chains=chains, pairs=[[a, c], [b, c]], screen="B++")


def test_sharing_and_multiplicity():
    row = diagram()
    book = s.catalog([row])
    assert book.stats([row]) == (1, 3, 2, 2)
    assert list(book.labels) == [" +024191522096?", " -000275474032?"]
    attack = np.arange(16, dtype=np.float32).reshape(2, 8)
    assert np.array_equal(book.adversary(attack)[0], (attack[0].astype(float) + 2 * attack[1]) / 3)
    z = np.array([1.0, 2.0])
    moves = s.check_orders([row], dict(sample=z))
    assert moves == {"sample": [0]}
    with pytest.raises(ValueError):
        book.project(np.array([1.0]))
    with pytest.raises(ValueError):
        book.adversary(np.zeros((1, 8)))
    with pytest.raises(ValueError):
        s.catalog([row, row])


def test_order_changes_forbidden():
    row = diagram()
    # Two different visible costs for equal lengths, despite a common target.
    row["chains"][row["pairs"][0][0]][-1] = 1000
    panel = s.catalog([row])
    prior = panel.fixed()
    assert len(panel.labels) == 3
    assert s.check_orders([row], {"prior": prior}) == {"prior": [1]}
    frozen = np.arange(6, dtype=np.float32).reshape(3, 2)
    for mode in s.BRANCHES:
        choices = s.policy(panel, mode, frozen, frozen)
        assert np.array_equal(choices, prior if mode == "guided" else np.zeros(3))
    fresh = deepcopy(row)
    fresh["id"] = "fresh"
    both = s.catalog([fresh, row])
    assert both.labels == panel.labels
    assert np.array_equal(both.index[0], both.index[1])
    assert s.check_orders([fresh, row], {"prior": prior}) == {"prior": [1, 1]}


def test_marker_uses_only_rounded_estimate():
    c = [1, [7, 8], 12, 123, 4, 2000]
    token = s.prompt.encode_chain(c)
    assert s.prior(token) == -s.prior(token.replace("+", "-"))
    assert 0.87 < s.prior(token) < 0.90
    assert s.prior(" -000275474000?") == 0
    for t in (None, " 0000?", " +000ABC000123?", " +00027547403?", " ±000275474030?"):
        with pytest.raises(ValueError):
            s.prior(t)


def test_residual_rounding():
    z = np.array([[1.1, 5.3], [1.0, 2.0]], dtype="f")
    a = z.copy()
    a[0, 0] = 1.2
    assert s.centered(a, z)[0] == (a[0, 0] - a[0, 1]) - (z[0, 0] - z[0, 1])
    with pytest.raises(ValueError):
        s.centered(a, z.astype(float))
    a[0, 0] = np.inf
    with pytest.raises(ValueError):
        s.centered(a, z)
