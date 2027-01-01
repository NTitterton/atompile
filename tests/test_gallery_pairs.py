"""Check the exact gear coordinates, edit codes, signed loads and counterfactual choices."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from scripts.workshop import gallery_pairs as g

p = g.p


@pytest.fixture(scope="module")
def data():
    return g.c.material(g.OUTPUT, g.PREFIX)


def test_archive(data):
    proof = json.loads(g.REPORT.read_bytes())
    assert g.digest(g.OUTPUT) == proof["sha256"]
    assert proof["program"] == g.digest(Path(g.__file__))
    assert g.OUTPUT.stat().st_size == proof["bytes"] < 1_000_000
    assert g.PREFIX + g.c.encode(data).strip() + b";\n" == g.OUTPUT.read_bytes()
    assert proof["sources"] == data["sources"]
    assert proof["driver"] == data["driver_sha256"]
    assert data["cad_notice"] == g.c.NOTICE.read_text()
    assert proof["wheels"] == 640 and data["atoms"] == proof["sites"] == 10095
    assert proof["caps"] == len(data["caps"]) == 877
    assert data["parent"] == p.cut.START
    assert (
        data["parent_sha256"]
        == proof["parent"]
        == "e4370d410a5a26e4c0a2732543cd46eae19829f31e84c543fcafcbc88e926a0f"
    )
    assert data["mass_mDa"] == 121998151 and data["torque"] == 1070
    assert data["sources"].items() >= g.PINS.items()
    g.checked(data["sources"])


def test_render_all_paths(data):
    assert g.recover(data) == 640
    arr = g.unpack(data["stock"])
    z, x, _ = arr
    assert z.shape == (11274,) and x.shape == (11274, 3)
    caps = {(a, b): xyz for a, b, xyz in data["caps"]}
    driver, body = g.c.cuts.stock()
    assert data["driver_sha256"] == g.verify_driver(g.Mesh(driver, body.base))
    assert list(map(len, data["rim"])) == [469, 413, 457, 455]
    assert data["rim"] == g.rim_groups(body)
    r = np.linalg.norm(body.xyz[:, :2], axis=1)
    groups = set(k for pair in data["rim"] for k in pair)
    assert groups == set(np.flatnonzero((z == 6) & (r >= 40)))
    for i in [0, 1, 22, 77, 131, 159]:
        row = data["layouts"][i]
        for j, fill in enumerate(row["menu"]):
            record, mask = g.study.reconstruct([*row["cut"], fill])
            gone = g.deletion(data, row, j)
            assert set(mask) == gone and not gone.intersection(groups)
            assert row["drift"][j] == record.checks["center_change_angstrom"]
            out = g.reconstruct(arr, caps, gone, row["sha256"][j])
            actual = g.c.pose(g.Mesh(driver, record.part))
            for a, b in zip(out, actual, strict=True):
                assert np.array_equal(a, b)
            degrees = np.bincount(out[2].ravel())
            assert np.array_equal(degrees, np.where(out[0] == 1, 1, 4))


def test_site_labels(data):
    g.validate(data)
    doc = json.loads(p.RESULT.read_bytes())
    picks = json.loads(p.PICKS.read_bytes())["decisions"]
    menu = json.loads(p.QUESTIONS.read_bytes())["panels"]["test"]
    assert data["optimal"] == {
        k: doc["by_pair"]["all"]["repair"][k]["optimal"] for k in data["players"]
    }
    assert len(data["players"]) == 7 and len(data["shared"]) == 80
    assert data["shared"] == doc["shared_best"]
    assert data["solved"] == doc["by_pair"]["all"]["repairs_in_band"]
    for i, (r, q, t) in enumerate(zip(data["layouts"], menu, doc["targets"], strict=True)):
        assert r["id"] == t["id"] == q["id"] == picks["order"][i]
        assert r["cut"] == q["removed"] and r["menu"] == q["menu"] == menu[i ^ 1]["menu"]
        assert r["margins"] == t["margins"]
        assert r["challenge"] == picks["diameter"]["league"][i]
        for key, v in data["players"].items():
            assert r["menu"][v[i]] == picks["restoration"][key][i]


def test_corrupt_readings(data):
    d = deepcopy(data)
    entry = next(r for r in d["layouts"] if any(r["angles"]))
    first = next(x for x in entry["angles"] if x)
    first[0][1] = float("inf")
    with pytest.raises(ValueError, match="signed prediction"):
        g.validate(d)
    d = deepcopy(data)
    d["shared"][3] = not d["shared"][3]
    with pytest.raises(ValueError, match="changed the outcome"):
        g.validate(d)
    d = deepcopy(data)
    d["players"]["league"][72] = -1
    with pytest.raises(ValueError, match="Bad repair choice"):
        g.validate(d)


def test_geometry_damage(data):
    d = deepcopy(data)
    d["stock"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Changed H16"):
        g.recover(d)
    d = deepcopy(data)
    d["caps"].append(d["caps"][0])
    with pytest.raises(ValueError, match="Repeated cap"):
        g.recover(d)
    d = deepcopy(data)
    d["layouts"][0]["sha256"].reverse()
    with pytest.raises(ValueError, match="Changed repaired atoms"):
        g.recover(d)
    d = deepcopy(data)
    d["layouts"][0]["cut"][1] = d["layouts"][0]["cut"][0]
    with pytest.raises(ValueError, match="Expected five cuts"):
        g.recover(d)
