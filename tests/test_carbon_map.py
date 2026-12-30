"""Audit every repair image against the atom inventory and measured screen."""

import base64
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def display():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path("scripts").resolve()))
        from workshop import carbon_map as drawing

        raw = drawing.PAGE.read_text()
        assert not any(t in raw for t in ("{{DATA}}", "fetch(", "script src=", "XMLHttpRequest"))
        body = json.loads(raw.split('id="data">')[1].split("</script>")[0])
        assert body == drawing.panel()
        assert drawing.page(body) == raw
        yield drawing, body


def decode(text, n):
    return np.frombuffer(base64.b64decode(text, validate=True), "<i2").reshape(-1, n).astype(int)


def test_geometry(display):
    drawing, body = display
    g = body["geometry"]
    deleted = set(g["absent"])
    sites = decode(g["xyz"], 4)
    bonds = decode(g["edges"], 2)
    assert body["mass"] == 130736706 and body["counts"] == [7310, 3584, 12828]
    assert len(sites) == len(set(sites[:, 0])) == 7784 and len(deleted) == 474
    assert len(g["patch"]) == len(set(g["patch"])) == 10
    base = drawing.swaps.cp.c.stock()[1]
    assert np.array_equal(sites[:, 0], np.flatnonzero(base.z == 6))
    assert np.max(abs(base.xyz[sites[:, 0]] - sites[:, 1:] / g["ticks"])) <= 0.0010001
    assert np.all(bonds[:, 0] < bonds[:, 1]) and len(np.unique(bonds, axis=0)) == 13823
    assert np.all(np.isin(bonds, sites[:, 0]))
    assert np.all(np.bincount(bonds.ravel()) <= 4)
    assert Counter(len(r["cut"]) for r in body["rows"]) == {8: 86, 2: 2}
    plan = drawing.source("return-exchange-plan")
    for i, row in enumerate(body["rows"]):
        cut, fill = set(row["cut"]), set(row["fill"])
        assert i == row["id"] and len(cut) == len(fill)
        assert not cut & deleted and fill <= deleted and not (cut | fill) & set(g["patch"])
        holes = sorted((deleted | cut) - fill)
        assert holes == sorted(drawing.swaps.task.game.edit(plan["row"], i, plan["deleted"]))
        assert np.count_nonzero(~np.isin(bonds, holes).any(axis=1)) == 12828
        assert row["gear"] == plan["children"][i]["carbon_sha256"]


def test_verdicts(display):
    drawing, body = display
    rows = body["rows"]
    assert body["sources"] == drawing.PINS
    assert len(rows) == len({r["gear"] for r in rows}) == 88
    assert round(body["original"], 5) == 0.22262
    assert round(body["scale"], 5) == 0.07116
    assert Counter(tuple(r["states"]) for r in rows) == {
        ("B", "B", "B"): 45,
        ("A", "B", "B"): 21,
        ("A", "A", "A"): 5,
        ("A", "missing", "missing"): 11,
        ("missing",) * 3: 6,
    }
    assert not rows[28]["valid"] and rows[28]["shift"] < 0.01
    assert not rows[63]["valid"] and rows[63]["shift"] is None
    assert set(rows[63]["selected"]) == {"supervised", "direct", "league"}
    assert [r["id"] for r in rows if r["service"]] == [16, 19, 20, 87]
    for row in rows:
        if row["valid"]:
            assert row["passed"] == (row["shift"] <= 0.01)
        if row["service"]:
            assert row["states"] == ["A"] * 3 and row["service"]["passed"] == 24
            assert not row["selected"] and row["service"]["margin"] > 0
    assert round(rows[19]["service"]["margin"], 4) == 0.2085


def test_protect_embedding(display, monkeypatch, tmp_path):
    drawing, _ = display
    page = drawing.page({"value": "</script>"})
    assert (
        "</script>"
        not in page.split('id="data">', 1)[1].split("<script>", 1)[0].rsplit("</script>", 1)[0]
    )
    path = tmp_path / "template.html"
    path.write_text("{{DATA}}{{DATA}}")
    monkeypatch.setattr(drawing, "TEXT", path)
    with pytest.raises(ValueError, match="template"):
        drawing.page({})
    monkeypatch.setitem(drawing.PINS, "reports/rim-patch.json", "f" * 64)
    with pytest.raises(ValueError, match="repair record"):
        drawing.source("rim-patch")
