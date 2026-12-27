"""An exported sample links one motor command, two sensor locations and one atomic clock."""

import base64
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def view(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import shaft_view

    return shaft_view


def history(v, method):
    end = 37 if method == "instant" else 145
    count = 1250
    m = dict(
        frames=end,
        run="test</script>",
        method=method,
        step_fs=0.2,
        steps_per_block=count,
        stage="drive",
        interval_ps=0.5,
        samples=1 + (end - 1) * count,
        pitch_ps=36.0,
        bias=1.25,
        gain=10,
        limit=2,
        load_pn_nm=-810,
    )
    t = np.arange(m["samples"]) * 0.0002
    rate = -v.d.PITCH / 36
    r = dict(
        time_ps=t,
        drive_rad=t * rate,
        output_rad=t * rate,
        mesh_nn=0 * t,
        load_ev=0.1 * t,
        command_ev=np.full_like(t, m["bias"] * m["load_pn_nm"] / v.d.TORQUE),
    )
    for col in ("drive", "output", "drive_rim", "output_rim"):
        r[col + "_rad_ps"] = np.full_like(t, rate)
    r["drive_rad_ps"][2 * count] *= -1
    r["drive_rad_ps"][3 * count] *= -1
    if method == "instant":
        r["command_ev"][2 * count : 4 * count] = 2 * m["load_pn_nm"] / v.d.TORQUE
    return m, r


@pytest.mark.parametrize("mode", ["instant", "average"])
def test_recorded_decisions(view, mode):
    m, r = history(view, mode)
    data = view.measurements(m, r)
    assert data["opposed"] == [1, 0]
    assert len(data["curves"][0]) == 50 * (m["frames"] - 1) + 1
    a, b = data["frames"][2:4]
    assert a["time"] == 0.5 and a["rates"][0] == [-1.0, 1.0]
    assert a["next"] and not b["next"]
    assert a["command"] == b["command"] == (2.0 if mode == "instant" else 1.25)
    assert data["frames"][-1]["command"] is None
    r["command_ev"][3] += 0.01
    with pytest.raises(ValueError, match="feedback"):
        view.measurements(m, r)


def unpack(x, kind):
    return np.frombuffer(gzip.decompress(base64.b64decode(x)), dtype=kind)


def test_positions_and_site_order(view):
    m, r = history(view, "instant")
    table, _ = view.data.reference()
    x = np.array([table[k + "_angstrom"].to_numpy() for k in ("x", "y", "z")]).T
    frames = [
        view.data.Frame(m["run"], j * 1250, j * 0.25, 1.0, x + j * 0.032, x * 0, x * 0)
        for j in range(37)
    ]
    source = view.render(m, table, frames, r, "a" * 64)
    assert source.count("</script>") == 2
    raw = json.loads(re.search('id="raw">(.*?)</script>', source)[1])
    assert raw["record"]["run"] == m["run"]
    labels = unpack(raw["atoms"], "u1")
    assert np.count_nonzero(labels & 16) == 870
    assert np.count_nonzero(labels & 8) == 960
    q = raw["xyz"]
    assert q["width"] == 1
    p = unpack(q["initial"], "<i2").astype(int)
    for frame, delta in zip(frames[1:], unpack(q["delta"], "i1").reshape(36, -1), strict=True):
        p += delta
        np.testing.assert_allclose(0.01 * p, frame.positions.ravel(), rtol=0, atol=0.005000001)
    frames[-1].positions[0, 2] += 2
    assert view.motion(frames, m)["width"] == 2
    with pytest.raises(ValueError, match="invalid"):
        view.motion(frames[1:], m)
    with pytest.raises(ValueError, match="Truncated"):
        view.motion(frames[:-1], m)
