"""Verify a new exchange parent against every physical action."""

from copy import deepcopy

import pytest

from nanollm.workshop import return_exchange as m


def test_geometry():
    d = m.parent()
    assert len(d["body_carbons"]) == 474
    assert d["available"] == 154
    assert d["pair_mDa"] == m.task.MASS


def test_report():
    if not m.PLAN.is_file():
        pytest.skip("Need the frozen inventory")
    report = m.frozen(m.digest(m.PLAN))
    ids = report["deleted"]
    row = report["row"]
    for i in (0, 39, 87):
        w, part = m.rotor(row, i, ids)
        child = report["children"][i]
        assert list(m.cp.p.composition(part)) == report["counts"]
        assert w == child["carbon_sha256"]
        softness, _ = m.search.spring.Network.build(part).solve()
        assert [round(float(v), 8) for v in 1 / softness] == child["k_A2"]
    bad = deepcopy(report)
    bad["children"].reverse()
    with pytest.raises(ValueError):
        m.task.inspect(bad)
    with pytest.raises(ValueError):
        m.frozen("a" * 64)
