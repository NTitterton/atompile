"""Require the compact illustration to carry all drawing and bond identities."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def page():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path("scripts").resolve()))
        from workshop import chain_view as v
    ready = v.study.FILES["grade"].exists()
    return v, v.payload(preview=not ready), ready


def decode(text, kind):
    return np.frombuffer(base64.b64decode(text, validate=True), dtype=kind)


def test_select_every_drawing(page):
    v, data, _ = page
    tags, z = decode(data["tags"], "i1"), decode(data["numbers"], "u1")
    xyz = decode(data["xyz"], "<i2").reshape(-1, 3) / data["scale"]
    bonds = decode(data["bonds"], "<u2").reshape(-1, 2)
    assert len(tags) == len(z) == len(xyz) == 9196
    assert set(tags.tolist()) == set(range(-5, 6))
    assert (z[tags < 0] == 1).all()
    assert (z[tags > 0] == 6).sum() == 26
    assert (z[tags > 0] == 1).sum() == 36
    assert (tags < 0).sum() == 26
    assert all(a < b for a, b in bonds)
    assert len(set(map(tuple, bonds))) == len(bonds)
    assert data["reference_mDa"] == 136335168
    assert len(data["rows"]) == 32 and data["limit_A"] == 0.05
    for i, row in enumerate(data["rows"]):
        active = np.array([True] + [bool(i & (1 << j)) for j in range(5)])
        keep = active[abs(tags)] == (tags >= 0)
        current = bonds[keep[bonds].all(1)]
        degree = np.bincount(current.ravel(), minlength=len(keep))
        np.testing.assert_array_equal(degree, np.where(keep, np.where(z == 1, 1, 4), 0))
        assert row["carbons"] == int((z[keep] == 6).sum())
        assert row["hydrogens"] == int((z[keep] == 1).sum())
        assert (
            row["pair_mDa"] == data["driver_mDa"] + 12011 * row["carbons"] + 1008 * row["hydrogens"]
        )
        assert row["tag"] == v.TAGS[i]
        assert (row["status"] == "excluded") == (row["shift_A"] > 0.05) == (i in (15, 16))
        assert ("angles" in row) == (row["status"] in ("passed", "failed"))


def test_cap_replacement(page):
    v, data, _ = page
    tags = decode(data["tags"], "i1")
    x = decode(data["xyz"], "<i2").reshape(-1, 3) / data["scale"]
    lattice = v.c.stock()[1]
    for i, g in enumerate(data["groups"], 1):
        assert g["hydrogens"] == [len(g["indices"]) + 2, len(g["indices"])]
        assert (tags[g["indices"]] == i).all()
        np.testing.assert_allclose(x[g["indices"]], lattice.xyz[g["sites"]], rtol=0, atol=0.001001)
    records = data["rows"]
    assert [records[i]["status"] for i in (0, 1, 7, 31)] == [
        "failed",
        "failed",
        "unresolved",
        "passed",
    ]
    assert (
        round(records[15]["shift_A"], 5) == 0.05871 and round(records[16]["shift_A"], 5) == 0.05374
    )
    assert max(records[0]["angles"]) > 40
    assert max(records[31]["angles"]) < 40
    with pytest.raises(ValueError, match="bounds"):
        v.encode([32768], "<i2")


def test_offline_controls(page):
    v, data, ready = page
    html = v.build(data)
    assert v.resources.MOORE_NOTICE.read_text().splitlines()[0].split(" ")[0] in html
    assert "<script src" not in html and "fetch(" not in html
    assert all(
        token in html for token in ('id="points"', 'id="switches"', 'id="showH"', 'id="save"')
    )
    actual = html.split('id="data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(actual) == data
    assert sum(q["status"] == "pending" for q in data["rows"]) == (0 if ready else 26)
    if v.FILE.exists():
        assert ready and v.FILE.read_text() == html
