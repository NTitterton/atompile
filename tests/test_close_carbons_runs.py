"""Isolated controls preserve the original atom indices and force rows."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from nanollm.workshop import close_carbons as w

c = w.q


def sample():
    x = np.array([[12.0, 0.0, 0.0], [10.0, 0.0, 0.0], [13.6, 0.0, 0.0], [8.4, 0.0, 0.0]])
    return c.h.mesh.Body(
        np.array([6, 6, 1, 6]),
        x,
        np.array([[0, 1], [0, 2], [3, 1]]),
        np.array([False, True, False, True]),
    )


def test_order():
    b = sample()
    f = w.fixture(b)
    order = np.argsort(f.order)
    assert np.array_equal(f.x[order], b.x)
    assert np.array_equal(f.order[f.bonds], b.bonds)
    assert np.array_equal(f.z[order], b.z)
    first, second = w.blocks(f, f.x)
    assert np.array_equal(first.xyz, b.x[b.hub])
    assert np.array_equal(second.xyz, b.x[~b.hub])
    assert not f.external(0).any()


def control(b, x=None):
    raw = w.pair.encode(b.x if x is None else x, np.zeros_like(b.x))
    return dict(
        atoms=np.frombuffer(raw, dtype="<f8").reshape(-1, 6).tolist(),
        state_sha256=hashlib.sha256(raw).hexdigest(),
        energy_eV=-15.0,
        fresh_eV=0.0,
        fresh_eV_A=0.0,
        solver=dict(refine=dict(finish="tolerance", residual_eV_A=0.0)),
    )


def test_control():
    b = sample()
    saved = control(b)
    limits = c.protocol()["limits"]
    x, report = c.control(b, saved, limits)
    assert np.array_equal(x, b.x)
    assert "lost" in report["reasons"]
    x = b.x.copy()
    x[0, 0] = 11.91
    x[2, 0] = 13.05
    assert not c.control(b, control(b, x), limits)[1]["reasons"]
    x[1, 0] = 9.99
    with pytest.raises(ValueError, match="anchor"):
        c.control(b, control(b, x), limits)
    for broken in (
        dict(saved, state_sha256="a" * 64),
        dict(saved, fresh_eV=float("nan")),
        dict(saved, atoms=saved["atoms"][:-1]),
        dict(saved, fresh_eV_A=-1.0),
    ):
        with pytest.raises(ValueError):
            c.control(b, broken, limits)
    weak = dict(saved, fresh_eV=1.0, solver=dict(refine=dict(finish="uphill", residual_eV_A=1.0)))
    reasons = c.control(b, weak, limits)[1]["reasons"]
    assert "solver" in reasons and "fresh_eV" in reasons


def test_no_overwrite(tmp_path):
    p = tmp_path / "safe.json"
    with pytest.raises(ValueError):
        w.store(p, b"A", check=True)
    w.store(p, b"A")
    w.store(p, b"A", check=True)
    with pytest.raises(ValueError):
        w.store(p, b"B")
    assert p.read_bytes() == b"A"
    link = tmp_path / "link"
    link.symlink_to(p)
    with pytest.raises(ValueError):
        w.store(link, b"A")
