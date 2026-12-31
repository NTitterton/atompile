"""Verify run boundaries and any recorded isolated and assembled comparisons."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.workshop import contact_bending as r


def test_inputs():
    cfg, header = r.study()
    assert header["protocol"] == r.m.PIN and cfg["reference"]["shafts_A"] == [150, 200]
    assert len(r.m.KEYS) == 4


def test_separation_keeps_shapes():
    xyz = np.array([[0.0, 1.0, 0.0], [2.0, 1.0, 4.0], [81.5, 0.0, -5.75], [84.0, 0.5, -7.5]])
    left = SimpleNamespace(z=[1, 6])
    frame = SimpleNamespace(axis=np.array(r.m.held.score.AXIS), driver=left, follower=left)
    sample = SimpleNamespace(assembly=frame, row={"valid": True}, stage="relaxed", values=xyz)
    for span in r.m.SPANS:
        far, x = r.test.separate(sample, span)
        np.testing.assert_array_equal(x[:2], xyz[:2])
        np.testing.assert_array_equal(x[2:] - far.axis, xyz[2:] - frame.axis)
        centered = r.test.shift(x, span)
        assert centered[0, 0] == -span / 2 and centered[2, 0] == span / 2
        assert r.m.clearance(x, 2) == span - 2
    sample.row["valid"] = False
    with pytest.raises(ValueError):
        r.test.separate(sample, 150)


def test_reference_record():
    if not r.BASE.is_file():
        pytest.skip("Awaiting separated references")
    doc = json.loads(r.BASE.read_bytes())
    assert doc["protocol"] == r.m.PIN and doc["measurements"] == r.digest(r.peaks.REPORT)
    assert doc["archive"] == r.digest(r.ATOMS)
    records = r.source.read(r.ATOMS, r.LIMIT)
    assert r.m.held.score.stamp(records) == doc["payload"]
    assert [v["key"] for v in records] == [list(k) for k in r.m.KEYS]
    for field, v in r.study()[1].items():
        assert doc[field] == v


def test_full_readings():
    if not r.OUT.is_file():
        pytest.skip("Awaiting separated energy checks")
    records = r.source.read(r.RAW, r.LIMIT)
    grades = json.loads(r.OUT.read_bytes())
    assert grades["archive"] == r.digest(r.RAW) and grades["reference"] == r.digest(r.BASE)
    assert grades["payload"] == r.m.held.score.stamp(records)
    assert grades["valid"] + len(grades["omissions"]) == len(records) == 256
    assert sum(q["metrics"] is not None for q in records) == grades["valid"]
    assert all(q["metrics"] is None for q in records if q["flags"] or q["checks"])
    primary = grades["paired"]["follower_max_carbon_A"]
    for branch in primary.values():
        for table in branch.values():
            assert table["matched"] + len(table["missing"]) == 32
            assert (table["full_difference"] is None) == bool(table["missing"])
