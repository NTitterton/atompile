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
    assert chart.content(data["data"], pin) == page
    for row in data["data"]:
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
