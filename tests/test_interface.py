from types import SimpleNamespace

import numpy as np
import pytest

from atompile.mobile import check_preparation
from nanollm.gears.interface import displace, nonparent


def test_preserve_sites_while_opening_gap():
    x = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.35, 0.0, 0.0], [1.35, 1.0, 0.0]])
    mask = np.array([True, False, False, True])
    edges = np.array([[0, 1], [2, 3]])
    fixture = SimpleNamespace(numbers=np.array([6, 1, 6, 6]), bonds=edges)
    contacts = nonparent(fixture, x)
    assert contacts == [(1, 2), (1, 3)]
    moved = displace(x, edges, mask, [(1, 2)], target=2.0)
    assert np.array_equal(x[mask], moved[mask])
    assert np.isclose(np.linalg.norm(moved[1] - moved[2]), 2.0, atol=0.001)
    assert np.linalg.norm(moved[0] - moved[1]) < 1.02
    assert nonparent(fixture, moved) == [] or nonparent(fixture, moved) == [(1, 3)]
    with pytest.raises(ValueError):
        displace(x, edges, mask, [(1, 0)])
    with pytest.raises(ValueError):
        displace(x, edges, mask, [(1, 2), (2, 1)])


def test_preparations_are_distinct():
    damped = dict(preparation=dict(algorithm="armijo-spring"))
    opened = dict(
        preparation=dict(algorithm="open-interface"),
        separation=dict(input_pairs=[[i, i + 11] for i in range(8)], seed=dict(within_cutoff=0)),
    )
    for study, actual in zip(("manual", "search", "opened"), ({}, damped, opened), strict=True):
        check_preparation(study, actual)
        for other in ({}, damped, opened):
            if other != actual:
                with pytest.raises(ValueError, match="Incorrect relaxation"):
                    check_preparation(study, other)
    opened["separation"]["seed"]["within_cutoff"] = 1
    with pytest.raises(ValueError, match="Incorrect interface"):
        check_preparation("opened", opened)
