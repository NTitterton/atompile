"""The offline drawing is lossless. A shelf of designs cannot imply a shelf of passes."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from scripts.workshop import gallery as g


@pytest.fixture(scope="module")
def archive():
    raw = g.OUT.read_bytes()
    assert raw.startswith(g.PREFIX.encode()) and raw.endswith(b";\n")
    data = json.loads(raw[len(g.PREFIX) : -2])
    assert g.render(data) == raw
    assert data["notice"] == g.NOTICE.read_text() and data["cad"] == g.CAD
    assert data["sources"] == g.SOURCES
    assert all(digest(Path(q)) == pin for q, pin in data["sources"].items())
    return data


def dec(data, kind):
    return np.frombuffer(base64.b64decode(data, validate=True), dtype=kind)


def test_sharing(archive):
    z = dec(archive["z"], "u1")
    xyz = dec(archive["xyz"], "<f8").reshape((-1, 3))
    assert len(z) == len(xyz) < 65536
    assert np.isfinite(xyz).all() and set(z) == {1, 6}
    used = set()
    for part in [archive["driver"], *(x["follower"] for x in archive["designs"].values())]:
        ids = dec(part["indices"], "<u2")
        bonds = dec(part["bonds"], "<u2").reshape((-1, 2))
        assert len(set(ids)) == part["atoms"] == len(ids)
        used.update(ids)
        assert len(bonds) == part["edges"] and bonds.max() < len(ids)
        numbers = z[ids]
        assert np.count_nonzero(numbers == 6) == part["carbon"]
        assert int(np.where(numbers == 6, 12011, 1008).sum()) == part["mass_mDa"]
        degree = np.bincount(bonds.ravel(), minlength=len(ids))
        assert (degree[numbers == 1] == 1).all()
        if part is archive["driver"]:
            # The original S8 drawing has three neighbours on 864 carbons.
            assert np.bincount(degree[numbers == 6]).tolist() == [0, 0, 0, 864, 2296]
        else:
            assert (degree[numbers == 6] == 4).all()
        lengths = np.linalg.norm(xyz[ids[bonds[:, 0]]] - xyz[ids[bonds[:, 1]]], axis=1)
        assert lengths.min() > 0.92 and lengths.max() < 1.82
    assert used == set(range(len(z)))


def test_installed_drawings(archive):
    assert archive["pose"] == dict(turn=0, register=5, span_A=81.5, axial_A=-5.75)
    rows = archive["designs"]
    assert len(rows) == 21
    assert {k for k, v in rows.items() if not v["static"]} == {
        "spiral.000",
        "vault.000",
        "fork.000",
    }
    zones = [t for v in rows.values() for s in v["static"] for t in s["cases"].values()]
    assert len(zones) == 288 + 48
    assert sum(not t["valid"] for t in zones) == 29
    assert sum(t["status"] != "resolved" for t in zones) == 6
    assert all(t["zero"] == "unresolved" for t in rows["free-98"]["static"])
    assert sum(t["status"] == "stopped" for t in zones) == 4
    for name, d in rows.items():
        assert d["mass_mDa"] == archive["driver"]["mass_mDa"] + d["follower"]["mass_mDa"]
        if d["study"] == "service-loads":
            raw = g.read("reports/service-loads.json")["bodies"][d["key"]]["levels"]
            assert d["static"] == [g.table(raw[x]) for x in ("low", "middle", "high")]
        elif d["study"] == "crossed-gears":
            assert d["static"] == [g.table(g.read("reports/crossed-loads.json")["results"][name])]
        else:
            assert d["study"] == "bounded-chains" and d["seed"] > 0
    assert rows["free-92"]["mass_mDa"] == 125_077_509
    assert rows["free-92"]["static"][1]["successes"] == 8
    assert rows["ring-94"]["mass_mDa"] == 127_773_596
    assert rows["free-92-indexed"]["mass_mDa"] == 125_494_117
    assert rows["search-296-uniform"]["static"][0]["successes"] == 0


def test_fail_closed():
    with pytest.raises(ValueError):
        g.render({"unexpected": "</script>"})
    with pytest.raises(ValueError):
        g.pack([0.25], "u1")
    args = np.zeros((2, 3)), np.array([1, 6])
    with pytest.raises(ValueError):
        g.part({}, *args, np.array([[0, 2]]))
    with pytest.raises(ValueError):
        g.part({}, *args, np.array([[0, 0]]))
    row = g.read("reports/crossed-loads.json")["results"]["ring-94-indexed"]
    row["successes"] -= 1
    with pytest.raises(ValueError):
        g.table(row)
