"""Freeze prior choices and verify the actual batching of all contact pairs."""

import numpy as np
import pytest

from nanollm.workshop import path_transfer as t


def test_ensemble():
    meta = t.header(t.PIN)
    assert len(meta["drawings"]) == 25
    assert len(t.previous.blocks(meta)) == 400
    assert all(v["mass_mDa"] == 115570736 for v in meta["drawings"].values())
    with pytest.raises(ValueError):
        t.header("0" * 64)


def test_reverse(monkeypatch):
    class Mock:
        def contacts(self, x):
            return x

    def stub(mesh, site, positions, lags, response, loads):
        assert len(lags) == 1401 and site == t.q.game.PILOT
        assert np.array_equal(positions, response)
        assert loads == (925, -925)
        ids = (positions * 1024).astype(int)
        return np.column_stack((ids, -ids)), float(ids.max()) * 1e-12

    monkeypatch.setattr(t.o.f, "coords", lambda m, s, a, b: a[:, 0])
    monkeypatch.setattr(t.first.grid, "bisect", stub)
    block = t.measure(Mock(), 15, False)
    assert block == t.measure(Mock(), 15, True)
    assert block["refined"] == [[i, -i] for i in range(15363, 16384, 4)]
    with pytest.raises(ValueError):
        t.measure(Mock(), 16, True)


def test_readings():
    if not t.REPORT.exists():
        pytest.skip("Waiting for three-quarter contact measurements")
    report = t.o.a.m.s.read(t.REPORT)
    cfg, spans, paths = t.sources(t.PIN)
    raw = t.o.decode(t.RAW)
    assert report["results"] == t.judge.grade(raw, cfg["words"], spans, paths)
    assert report["results"]["readings"] == 204800
    assert report["raw"] == dict(sha256=t.digest(t.RAW), payload=t.o.a.stamp(raw))
    assert all(report[k] == v for k, v in t.header(t.PIN).items())
