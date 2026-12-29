"""Constrain the summed force and exercise departures and returns on a real drawing."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import shared_states as a
from nanollm.workshop import shared_load as s


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import shared_cycles

    return shared_cycles


def test_frame(lab):
    plan = s.check(s.digest(s.PLAN))
    _, parts = lab.earlier.plan()
    for key, rotor in parts.items():
        reference = lab.p.model.Fixture.build(rotor, 2)
        f = lab.frame(rotor, [0, 0, a.design.COUNT, 0, 0, 0, 0, 0])
        assert np.allclose(f.load, reference.load, atol=1e-14, rtol=0)
        assert np.array_equal(f.hub, reference.hub)
        for name, v in plan["drawings"][key]["layouts"].items():
            x = lab.frame(rotor, v["shares"])
            assert np.array_equal(x.order, f.order)
            assert np.allclose(1.0, np.cross(x.x, x.load)[:, 2].sum(), atol=1e-11, rtol=0)
            assert not x.external(0).any()
            assert np.max(np.abs(x.load[x.hub])) == 0
            for sign in a.SIGNS:
                net = x.external(sign).sum(axis=0) * 10 * a.EV_TO_PN_NM
                assert np.allclose(net, np.array(v["net_pN"]) * sign / 1000, atol=1e-9, rtol=0)
            if name in ("four", "eight"):
                assert np.linalg.norm(net) < 1e-5


def test_movement_and_return(lab):
    _, fleet = lab.earlier.plan()
    part = fleet["previous"]
    z, x = part.atoms.numbers, part.atoms.xyz
    plan = s.points.p.report("shared-load-plan")
    shares = plan["drawings"]["previous"]["layouts"]["eight"]["shares"]
    hub, y = a.applied(z, x, shares)
    d = y * 0.001
    start = np.column_stack([x, np.zeros_like(x)])
    load = np.column_stack([x + d, -y * 1000 / a.EV_TO_PN_NM])
    frame = lab.frame(part, shares)
    k = frame.order
    before = lab.p.model.diagnostics(frame, x[k], x[k], 0.0, start[k, 3:], 0)
    measured = lab.p.model.diagnostics(frame, x[k], load[k, :3], 1.0, load[k, 3:], 1000)
    off = lab.p.model.diagnostics(frame, load[k, :3], x[k], 0.0, start[k, 3:], 0)
    proof = a.check(z, x, shares, x, load, measured)
    release = a.check(z, x, shares, load[:, :3], start, off)
    assert proof["shift"] > 0 and release["shift"] < 0
    checks = a.off(z, start, load, start, before, measured, off, release, shares, x)
    assert checks["released_shift"] == checks["change_eV"] == 0
    with pytest.raises(ValueError):
        a.check(z, x, shares, x, load, dict(measured, shift=0))
    load[hub, :3] += 0.0001
    with pytest.raises(ValueError):
        a.check(z, x, shares, x, load, measured)


def test_stopped(lab, tmp_path, monkeypatch):
    def stop(*_):
        raise ValueError(lab.earlier.sim.lab.FAILURES[0])

    monkeypatch.setattr(lab.p.original, "reading", stop)

    class Fake:
        order = [0]

    args = (None, None, None, Fake(), None, None, tmp_path, "one", 1000, (None, np.zeros((1, 6))))
    result, state = lab.solve(*args)
    assert state is None and result["failure"]
    (tmp_path / "one.bin").touch()
    with pytest.raises(ValueError):
        lab.solve(*args)


@pytest.mark.skipif(not s.OUT.exists(), reason="Waiting for both combined load passes")
def test_frozen_results(lab):
    q = json.loads(s.OUT.read_bytes())
    plan = s.check(q["plan"])
    records = lab.archive(None, False)
    _, limits = lab.earlier.settings()
    assert len(records) == 15 and q["loads"] == 30 and q["unique"] == 12
    assert lab.summary(plan, q["plan"], records, limits) == q
    for name in a.design.BODIES:
        assert q["outcomes"][name]["four"] == q["outcomes"][name]["eight"]
