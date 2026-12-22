"""Check that a repeated scan and its v1 reference remain distinguishable."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture()
def stock(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import joint_stock

    return joint_stock


def test_original_and_repeated_bits(stock):
    a = np.array([[1, -8, +0.0], [-1, 0.25, -0.0]], np.float32)
    b = a.copy()
    b[0] = np.nextafter(b[0], np.float32(np.inf))
    b[1, 1] = np.nextafter(np.nextafter(b[1, 1], np.float32(0)), np.float32(0))
    b[1, 2] = 0.0
    before = b.tobytes()
    item = stock.differences(a, b)
    assert [r["ulp"] for r in item["changes"]] == [1, 1, 1, 2, 0]
    proof = dict(grids=[dict(clock=0, readings=item)])
    v = stock.original(b, 0, proof)
    assert v.tobytes() == a.tobytes()
    assert b.tobytes() == before
    with pytest.raises(ValueError, match="repeat"):
        stock.original(a, 0, proof)
    with pytest.raises(ValueError, match="repeat"):
        stock.original(b.T, 0, proof)
    bad = deepcopy(proof)
    bad["grids"][0]["readings"]["changes"].pop()
    with pytest.raises(ValueError, match="recover"):
        stock.original(b, 0, bad)
    bad = deepcopy(proof)
    bad["grids"][0]["readings"]["changes"][1]["repeat"] = -8
    with pytest.raises(ValueError, match="recorded"):
        stock.original(b, 0, bad)


def test_identical_and_different_grids(stock):
    x = np.zeros((101, 100), dtype=np.float32)
    item = stock.differences(x, x)
    assert item["changes"] == []
    assert item["reference"] == item["replica"]
    for bad in (x.astype(np.float64), x.ravel(), x + np.float32(np.nan)):
        with pytest.raises(ValueError, match="finite"):
            stock.differences(x, bad)
    with pytest.raises(ValueError, match="Substantial"):
        stock.differences(x, x + 1)


def test_comparison_profiles_identical_motions(stock):
    x = stock.fast_command.grid().data[stock.jm.PAIR_INDEX]
    comparison = stock.compare(x, x.copy())
    assert comparison["cases"] == 320 * 75 * 4
    assert not comparison["flags"] and not comparison["changes"]
    assert comparison["decisions"] == {"motion.direct": [], "interpolated": []}
