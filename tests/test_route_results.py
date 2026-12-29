"""Verify the paths and the matching cuts in all measured drawings."""

import json
from pathlib import Path


def test_routes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import check_routes as steps

    record = json.loads(steps.OUTPUT.read_bytes())
    assert record == steps.study(record)
    cases = record["cases"]
    assert all(q["hub"] == 1587 and q["rim"] == 6 * 24 for q in cases.values())
    assert sum(q[kind]["count"] for q in cases.values() for kind in ("sites", "bonds")) == 1992
    family = ["updated-240317", "240317-refresh-296", "240317-refresh-434"]
    assert [cases[k]["bonds"]["count"] for k in family] == [48, 40, 37]
    assert [cases[k]["sites"]["count"] for k in family] == [48, 39, 37]
    full = [q for q in cases.values() if q["sites"]["count"] == 48 and q["deflection_mdeg"]]
    assert min(q["deflection_mdeg"][0] for q in full) < 20
    assert max(q["deflection_mdeg"][0] for q in full) > 40
    assert any(q["status"] == "passed" for q in full)
