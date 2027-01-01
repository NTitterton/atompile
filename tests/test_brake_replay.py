"""Cross-check measured direct contacts after numeric and Parquet conversion."""

import json

import pytest

from atompile import brake_replay as a
from atompile.fetch import digest


def test_original_direct_grid_is_separate():
    keys = a.reference_keys()
    assert len(keys) == len(set(keys)) == 160
    for panel in a.steps:
        for i in range(5):
            assert len([k for k in keys if k[0] == panel and k[-1] == i]) == 16
    with pytest.raises(ValueError):
        a.physical.keys([a.ref])
    with pytest.raises(ValueError):
        a.reconstruct([], [a.ref], {a.ref: {}}, {})
    with pytest.raises(ValueError):
        a.reference_band(dict(name="x", mass_mDa=a.loads.MASS), [], {})


def test_receipt_mismatches():
    with pytest.raises(ValueError):
        a.require({}, {})
    with pytest.raises(ValueError):
        a.expect(dict(q=False), q=0)
    with pytest.raises(ValueError):
        a.expect(dict(q=3), q=3.0)
    with pytest.raises(ValueError):
        a.expect(dict(q=3), v=3)
    a.expect(dict(picks=[1, 2], v=0), picks=[1, 2])


def test_direct_nominees_when_measured():
    if not a.physical.OUT.is_file():
        pytest.skip("Pending direct nominations")
    fresh = json.loads(a.physical.OUT.read_bytes())
    refined = json.loads(a.transfer.OUT.read_bytes())
    assert a.physical.roster(refined) == fresh["names"]
    assert fresh["finalists"] == digest(a.transfer.OUT)
    assert fresh["recorded"] == fresh["repeated"] == 1280 * len(fresh["names"])
    assert fresh["reused"] == 1280
    assert fresh["profiles"][a.ref]["robust"] == 81
    assert fresh["profiles"][a.ref]["score"] == 0.40465951171875
