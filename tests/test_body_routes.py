"""Topology diagnostics use the protected 32 to 36 Å annulus only."""

import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import body_routes as r


def test_sections():
    m = r.Routes()
    assert m.direct([]) == [30, 90, 150, 210, 270, 330]
    assert all(len(x) == 24 for x in m.sections.values())
    for ids in [[-1], m.sections[30], m.body.sites[:3][::-1], np.array([1.5])]:
        with pytest.raises(ValueError):
            m.direct(ids)
    choices = json.loads(Path("reports/body-topology.json").read_bytes())["searches"]
    for k, arm in choices.items():
        for q in arm.values():
            ids = q["choice"]["removed_carbon_ids"]
            assert m.direct(ids) == ([90, 150, 270, 330] if k == "fixed" else m.direct([]))


def test_routes_record(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import body_routes as script

    out = json.loads(Path("reports/body-routes.json").read_bytes())
    assert out == script.run()
    assert out["common"] == 0
    assert {k: r["drawings"] for k, r in out["all_eligible"].items()} == {
        "4": 241,
        "5": 1,
        "6": 204,
    }
    assert out["all_eligible"]["4"]["maximum"] < out["all_eligible"]["6"]["minimum"]
    for seed, step in (("240317", 8), ("240318", 7), ("240319", 7)):
        path = out["experiments"]["fixed"]["by_seed"][seed]["trajectory"]
        assert all(row["count"] == 6 for row in path[: step - 1])
        assert all(row["count"] == 4 for row in path[step - 1 :])


def test_parent_must_be_intermediate():
    child = dict(id=1, parent=0, result="eligible", new=[2], carbon_sha256=r.c.stamp([1, 2]))
    root = dict(id=0, parent=-1, result="intermediate", new=[1], carbon_sha256=r.c.stamp([1]))
    assert [ids.tolist() for row, ids in r.accepted([root, child])] == [[1], [1, 2]]
    with pytest.raises(ValueError, match="step"):
        list(r.accepted([root, {**child, "new": [1]}]))
    with pytest.raises(ValueError, match="lineage"):
        list(r.accepted([{**root, "result": "eligible"}, child]))
    with pytest.raises(ValueError, match="deletion"):
        list(r.accepted([root, {**child, "new": [3]}]))
