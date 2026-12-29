"""Check each displayed atom count, displacement and twist against the reading."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def viewer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import loaded_view

    return loaded_view


def test_coordinates(viewer):
    p = np.arange(-32768, 32768)
    assert np.array_equal(viewer.decode(viewer.binary(p), len(p), 1)[:, 0], p)
    for bad in (-32769, 32768, np.inf, np.nan):
        with pytest.raises(ValueError, match="range"):
            viewer.binary([[bad]])


def test_states(viewer):
    file = viewer.FILE.read_text()
    data = json.loads(
        file.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
    )
    assert file == viewer.build(data)
    assert data["band"] == [20, 40] and data["reference"] == 136335168
    original, again = (viewer.readings(i)[0] for i in range(2))
    assert [p["status"] for p in data["shapes"]] == ["passed", "passed", "failed"]
    assert [p["mass"] for p in data["shapes"]] == [122698396, 115154128, 113514414]
    for i, (q, name) in enumerate(zip(data["shapes"], viewer.FAMILY, strict=True)):
        d = again if i else original
        assert q["name"] == name
        n = q["n"]
        z = viewer.decode(q["species"], n, 1, kind="u1")
        assert set(z.ravel()) == {1, 6}
        assert int((z == 1).sum()) == q["hydrogens"]
        assert q["grade"] == d["judgments"][name]
        frames = q["frames"]
        start = viewer.decode(frames[0]["xyz"], n, 3, viewer.BASE)
        radius = np.linalg.norm(start[:, :2], axis=1)
        rim = radius > 40.01
        fixed = radius < 9.99
        assert fixed.sum() > 1750 and rim.sum() > 3000
        rows = d["readings"][name]
        assert len(frames) == len(rows) == 9
        for j, (frame, row) in enumerate(zip(frames, rows, strict=True)):
            assert frame["angle"] == row["angle_mdeg"] - rows[0]["angle_mdeg"]
            assert frame["load"] == row["load_pN_nm"]
            assert frame["shift"] == row["max_departure_A"]
            assert frame["sha256"] == row["state_sha256"]
            if not j:
                continue
            x = viewer.decode(frame["xyz"], n, 3, frame["scale"])
            assert np.max(np.linalg.norm(x, axis=1)) == pytest.approx(
                frame["shift"], abs=0.87 / frame["scale"]
            )
            assert (x[fixed] == 0).all()
            theta = math.radians(frame["angle"] / 1000)
            a, b = start[rim, :2].T
            co, si = math.cos(theta), math.sin(theta)
            target = np.column_stack(
                ((co - 1) * a - si * b, si * a + (co - 1) * b, np.zeros_like(b))
            )
            np.testing.assert_allclose(
                x[rim], target, atol=0.51 / frame["scale"] + 0.0015 * abs(theta), rtol=0
            )
