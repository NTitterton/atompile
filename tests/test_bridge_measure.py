"""Run the inventory protocol and its resume checks on a tiny synthetic elasticity model."""

import pytest

from atompile import bridge_screen as score
from scripts.workshop import bridge_screen as job


def test_two_pass(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    pytest.importorskip("ase")
    from nanollm.workshop import bridge_measure as run

    planned = [
        dict(name=score.identifier(16, i), carbon_sha256=score.b.stamp(i)) for i in range(67)
    ]
    angles = {k + sign: 24.0 + i for i, k in enumerate(score.b.AXES) for sign in "+-"}
    f = dict(k_A2=[100.0] * 4, angles_mdeg=angles)
    seen = []

    def simulate(features, drawing, reverse):
        seen.append(drawing["name"])
        return score.record(features, drawing, [110.0] * 4)

    monkeypatch.setattr(run, "solve", simulate)
    key = job.bind("a" * 64)
    for mode in ("measure", "measure", "repeat", "repeat"):
        job.compute(tmp_path, mode, f, planned, key, 1)
    expected = [p["name"] for p in planned]
    assert seen == expected + expected[::-1]
    rows = job.collect(tmp_path, f, planned, key)
    assert len(rows) == 67 and rows[0]["name"] == planned[0]["name"]
    with pytest.raises(ValueError):
        job.collect(tmp_path, f, planned, "x")
    with pytest.raises(ValueError):
        job.compute(tmp_path, "measure", f, planned, key, 1)
    path = job.location(tmp_path, "measure", 0)
    path.write_bytes(path.read_bytes().replace(b"110.0", b"120.0"))
    with pytest.raises(ValueError):
        job.collect(tmp_path, f, planned, key)
