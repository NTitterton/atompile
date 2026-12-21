"""Keep phase violations and their exact timing during display compression."""

import base64
import importlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def chart(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("governor_view")


def test_keep_each_side_of_the_limit(chart):
    phase = np.array([-0.3, -0.300001, -0.299999, 0, 0.3, 0.300001, 0.299999])
    samples = chart.phases(phase)
    assert samples.tolist() == [-3000, -3001, -3000, 0, 3000, 3001, 3000]
    assert np.array_equal(abs(samples) > 3000, abs(phase) > 0.30)
    assert np.array_equal(
        np.frombuffer(base64.b64decode(chart.pack(samples)), dtype="<i2"), samples
    )
    with pytest.raises(ValueError):
        chart.phases(np.array([np.nan]))
    with pytest.raises(ValueError):
        chart.pack(np.array([-40000]))


def test_only_fully_paired_records(chart):
    rows = [
        dict(slot=i, sign=j, seat=k, speed=m, dt=n, key="<unsafe>")
        for i, j, k, m, n in product(
            range(9), (-1, 1), ("free", "loaded"), ("at-rest", "moving"), (5, 10)
        )
    ]
    page = chart.content(rows, "a" * 64)
    assert "__GOVERNOR__" not in page and "<unsafe>" not in page
    assert "fetch(" not in page and "script src" not in page
    with pytest.raises(ValueError):
        chart.content(rows[:-1], "0" * 64)
    with pytest.raises(ValueError):
        chart.content(rows + rows[-1:], "0" * 64)


def test_public_chart(chart):
    file = chart.VIEW
    if not file.exists():
        pytest.skip("Requires the published governor dataset chart")
    pin = json.loads(Path("reports/governor.json").read_bytes())["sha256"]
    page = file.read_text()
    data = json.loads(page.split('id="data">', 1)[1].split("</script>", 1)[0])
    assert data["sha256"] == pin and len(page.encode()) < 1000000
    assert chart.content(data["data"], pin, data["geometry"]) == page
    events = json.loads(Path("reports/phase-sector.json").read_bytes())
    assert events["source"] == pin
    pitches = {x["id"]: x["peak"]["pitch"] for x in events["observations"]}
    assert len(pitches) == 144
    for row in data["data"]:
        assert row["peak_angle"] == pitches.pop(row["key"])
        gap = cutaway_clearance(data["geometry"], row)
        assert gap.shape == (2, data["window"])
        assert (gap > 0).all() and (gap < 4).all()
        envelope = np.frombuffer(base64.b64decode(row["envelope"]), dtype="<i2").reshape(-1, 2)
        detail = np.frombuffer(base64.b64decode(row["detail"]), dtype="<i2").reshape(-1, 7)
        assert len(envelope) == 4800 // data["block"] and len(detail) == data["window"]
        assert (envelope[:, 0] <= envelope[:, 1]).all()
        assert (detail[:, 2] <= np.minimum(*detail[:, :2].T)).all()
        assert (detail[:, 3] >= np.maximum(*detail[:, :2].T)).all()
        assert np.array_equal(detail[1:, 0], detail[:-1, 1])
        assert (abs(envelope) > 3000).any() == (row["first"] is not None)
        assert (row["first"] is not None) == ("phase" in row["failures"])
        if row["first"] is not None:
            i = int(np.ceil(row["first"] - row["start"])) - 1
            assert 0 <= i < len(detail) and detail[i, 6] > 0
        assert row["passed"] == (len(row["failures"]) == 0)


def cutaway_clearance(geometry, row):
    """Reconstruct both displayed 3D contacts from the browser's integers."""

    def unpack(obj, count):
        return np.frombuffer(base64.b64decode(obj), dtype="<i2").reshape(-1, count)

    def side(body, ids, angle):
        sites = unpack(body["sites"], 4)
        bonds = unpack(body["bonds"], 2)
        assert bonds.min() >= 0 and bonds.max() < len(sites)
        assert ids.min() >= 0 and ids.max() < len(sites)
        x, y, z, number = sites[ids].T
        assert set(number) <= {1, 6}
        rot = (x + 1j * y) * np.exp(1j * angle)
        return rot / geometry["scale"], z / geometry["scale"], number

    a, b, travel, i, j, k, m = unpack(row["poses"], 7).T
    unit = geometry["angles"]
    result = []
    for up, left, right in [(0, i, j), (1, k, m)]:
        p, h, n = side(geometry["driver"], left, a / unit + up * np.pi / 8)
        q, z_out, r = side(geometry["follower"], right, b / unit - up * np.pi / 32)
        diameter = row["scale"] * (2.65 + 0.375 * ((n == 6).astype(int) + (r == 6)))
        d = np.hypot(abs(q - p + row["span"] + travel / unit), z_out - h + row["axial"] - 7 * up)
        result.append(d / diameter)
    return np.asarray(result)


def test_rounded_contacts_against_measured_clearance(chart):
    folder = Path("artifacts/experiments/governor")
    if not chart.VIEW.exists() or not folder.is_dir():
        pytest.skip("Requires both the public view and its original recordings")
    data = json.loads(chart.VIEW.read_text().split('id="data">', 1)[1].split("</script>", 1)[0])
    store = chart.Library(folder, sha256=data["sha256"])
    errors = []
    for row in data["data"]:
        trial = store[row["key"]]
        start = row["start"]
        measured = trial.state["min_r_over_sigma"][start : start + data["window"]]
        errors.extend(abs(cutaway_clearance(data["geometry"], row).min(0) - measured))
    assert len(errors) == 144 * 64
    assert max(errors) < 0.006
