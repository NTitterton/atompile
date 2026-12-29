"""Recheck the torque code on already known angular positions and repeated drawings."""

import numpy as np
import pytest

from nanollm.workshop import angle_validation as v


def test_earlier():
    original = v.earlier()
    assert set(original) == set(v.q.game.NOMINAL.values())
    for name, vector in original.items():
        assert np.asarray(vector).shape == (1024, 2)
        stat = v.results.summary(np.asarray(vector))
        assert stat["rms"] == pytest.approx(173.113 if name == "0" * 16 else 182.186, abs=0.00051)


def test_profile(monkeypatch):
    if not v.t.parts.LIBRARY.exists():
        pytest.skip("Build the contact kernel")
    mesh = v.search.p.assembly("0" * 16)[0]
    # Known primary positions only. Never use validation midpoints for development.
    expected = v.earlier()["0" * 16][:16]
    monkeypatch.setattr(v.q, "LEVELS", (925, -925))
    indices = np.arange(16) * 8
    actual = v.profile(mesh, indices, False)
    assert actual == v.profile(mesh, indices, True)
    assert [r[:2] for r in actual["refined"]] == expected
    assert len(actual["interpolated"]) == 16
    assert len(actual["refined"][0]) == 2 and actual["residual"] < 1e-5


def test_split(monkeypatch, tmp_path):
    w = "3" * 16
    meta = {"drawings": {w: dict(fake=1)}}
    assert len(v.tasks(meta)) == 32
    monkeypatch.setattr(v, "N", 16)
    monkeypatch.setattr(v, "CHUNK", 16)
    monkeypatch.setattr(v.search.p, "assembly", lambda word: ("mesh", dict(fake=1)))
    monkeypatch.setattr(v.search.p, "eligible", lambda word: True)
    sample = dict(interpolated=[[1, 2]] * 8, refined=[[1, 2, 3, 4, 5, 6]] * 16, residual=1e-10)
    monkeypatch.setattr(v, "profile", lambda *args: sample)
    args = (tmp_path, w, 0, meta["drawings"][w])
    with pytest.raises(ValueError):
        v.trial((*args, True, 1))
    h = v.trial((*args, False, 1))
    assert v.trial((*args, True, 1)) == h
    v.a.scan.write_once(tmp_path / "inputs.json", v.a.WRITE(meta), False)
    for name in ("first", "repeat"):
        v.a.scan.write_once(tmp_path / (name + ".json"), v.a.WRITE([h]), False)
    assert v.gathered(tmp_path, meta) == {w: sample}
    monkeypatch.setattr(v, "profile", lambda *args: sample | dict(residual=1e-9))
    with pytest.raises(ValueError):
        v.trial((*args, True, 1))
