"""Exercise reload initialization, numerical stops and the independent atom audit."""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.workshop import reloaded_rims as r


def setup(monkeypatch, stop=None):
    z = np.array([6, 6, 1])
    x = np.array([[1.0, 2, 0], [13.0, 0, 1], [14.0, 0, 1]])
    hub = np.array([True, False, False])
    body = r.q.h.mesh.Body(z, x, np.array([[0, 1], [1, 2]]), hub)
    moved = x.copy()
    moved[-1, -1] += 0.15
    base = r.q.h.mesh.Assembly(body, body, np.array([30.0, 0, 0]))
    assembly = replace(base, follower=r.q.change(body, moved))
    desc = dict(
        turn=0.5,
        drawing="test",
        sign=-1,
        load_pN_nm=-925,
        coordinates_sha256=r.q.signature(assembly.initial),
        rigid=dict(lag=0.1),
    )
    case = r.q.Prepared(desc, base, assembly)
    monkeypatch.setattr(r.q, "SITES", 6)

    def change(frame):
        assert frame.follower is base.follower
        return "same"

    def minimize(compute, frame, metric, load):
        assert frame.follower is assembly.follower and metric == "same" and load == -925
        before = frame.positions(frame.zeros())
        assert np.array_equal(before, assembly.initial)
        assert compute(before)[0] == 0.0
        if stop:
            raise ValueError(stop)
        return frame.zeros(), dict(initial_eV=0.0, turn_rad=0.0, drop_eV=0.0)

    @contextmanager
    def forces(*args, **kwargs):
        yield SimpleNamespace(version=r.pair.VERSION, compute=lambda at: (0.0, at.copy()))

    def evaluate(frame, y, forces):
        assert frame.follower is base.follower and np.array_equal(y, forces)
        return dict(driver=dict(total_pN_nm=0.0), follower=dict(total_pN_nm=0.0, angle_rad=0.0))

    monkeypatch.setattr(r.solve, "Change", change)
    monkeypatch.setattr(r.solve, "minimize", minimize)
    monkeypatch.setattr(r.stationary, "forces", forces)
    monkeypatch.setattr(r.ms, "evaluate", evaluate)
    return case


def test_prepared_solver(monkeypatch, tmp_path):
    case = setup(monkeypatch)
    row, raw = r.measure(None, None, case)
    assert row["lag"] == 0.1 and row["stop"] is None
    proof = r.probe(None, None, case, row, raw)
    assert (
        proof["error_pN_nm"] == 0
        and proof["force_error_eV_A"] == 0
        and len(proof["derivatives"]) == 2
    )
    item = dict(record=row)
    path = tmp_path / "k.bin"
    path.write_bytes(raw)
    assert r.blocks(tmp_path, "k", case, item) == raw
    for corrupted in (b"", raw[:-1] + bytes([raw[-1] ^ 1])):
        path.write_bytes(corrupted)
        with pytest.raises(ValueError):
            r.blocks(tmp_path, "k", case, item)
    case.details["coordinates_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="prepared"):
        r.measure(None, None, case)


def test_keep_solver_stops(monkeypatch):
    case = setup(monkeypatch, "Non-finite energy")
    row, raw = r.measure(None, None, case)
    assert row["stop"] == "Non-finite energy" and row["state"] is None and raw is None
    assert r.probe(None, None, case, row, raw) == dict(stop=row["stop"])
    with pytest.raises(ValueError):
        r.probe(None, None, case, row, b"extra")
    case = setup(monkeypatch, "outside the protocol")
    with pytest.raises(ValueError, match="outside"):
        r.measure(None, None, case)
