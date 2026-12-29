"""Payoff and deployment checks independent of any saved response files."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import exchange_panels as p


def test_defeat_and_rotation():
    x = np.zeros((4, 16), dtype=np.int64)
    x[0, :] = p.FAILED
    x[1, :8] = 2000
    x[1, 0] = -2000
    x[1, 8:] = 2000
    x[2, :8] = 500
    x[3] = x[2]
    assert p.best(x) == [2, 1]
    normal = p.game(x)
    np.testing.assert_array_equal(normal[0], -1)
    np.testing.assert_array_equal(normal[1], [-0.5] + [0.0] * 7)
    np.testing.assert_allclose(normal[2], 0.2)
    np.testing.assert_allclose(p.game(x, True)[1], 0.5)


def test_bad_gain():
    x = np.zeros((1, 16), dtype=np.int64)
    for broken in (
        x[:, :15],
        x[:0],
        x.astype(float),
        x.astype(np.uint64),
        x + p.MAX,
        x + p.FAILED - 1,
    ):
        with pytest.raises(ValueError):
            p.game(broken)
    x[0, 0] = p.FAILED
    with pytest.raises(ValueError):
        p.game(x)
    x[:, :] = -1000000
    assert (p.game(x) > -1).all()


def test_which_legal_pairs():
    rows = [dict(pairs=[None] * 5), dict(pairs=[None])]
    a = {"controls": {k: [0, 0] for k in p.CONTROLS}}
    for i, view in enumerate(p.VIEWS):
        a[view] = dict(
            designers={k: [i, 0] for k in p.DESIGNERS}, testers={k: [5, 5] for k in p.TESTERS}
        )
    a["controls"]["estimate"] = [2, 0]
    a["original"]["designers"]["base"] = [3, 0]
    assert p.deployed(a, rows) == [[0, 1, 2, 3], [0]]
    for issue in ("view", "first", "tester", "index", "model", "action"):
        changed = deepcopy(a)
        if issue == "view":
            del changed["reverse"]
        if issue == "first":
            changed["controls"]["first"][0] = 2
        if issue == "tester":
            changed["original"]["testers"][p.TESTERS[0]] = [0, 8]
        if issue == "index":
            changed["reverse"]["designers"]["base"] = [0, True]
        if issue == "model":
            del changed["original"]["designers"][p.DESIGNERS[-1]]
        if issue == "action":
            changed["controls"]["linear"] = [5, 0]
        with pytest.raises(ValueError):
            p.deployed(changed, rows)
