"""Longer runs must not alter the pinned short-run implementation."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def deep(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import turn_refine

    return turn_refine


def test_upper_bound_is_the_only_difference(deep):
    for name, data in deep.sources().items():
        before = (deep.SOURCE / name).read_bytes()
        if name == "contact.c":
            assert before == data
        else:
            assert len(before) == len(data)
            assert [(chr(a), chr(b)) for a, b in zip(before, data, strict=True) if a != b] == [
                ("5", "8")
            ]
    assert 288 / (deep.FINE / 1000) == 7_372_800


def test_shared_trajectory(deep):
    import numpy as np

    from nanollm.gears import dynamics

    if (
        not (deep.SOURCE / "_trajectory.so").exists()
        or not (deep.study.DATA / "manifest.json").is_file()
    ):
        pytest.skip("Requires installed kernels and Full Turns")
    p = deep.study.Plan.load()
    code, _, _, setup, _ = next(deep.schedule(p))
    assert code == "101"
    short = deep.study.replace(setup, pitches=0.02)
    args = p.mesh, short.span, short.axial, short.clock, short.load
    kw = dict(pitch_ps=short.pitch, pitches=short.pitches, dt=short.dt, fast=True)
    native = dynamics.integrator()
    baseline = dynamics.drive(*args, **kw)
    with deep.extended() as (solver, _):
        trial = solver.drive(*args, **kw)
        assert np.array_equal(baseline.trace, trial.trace)
        assert baseline.metrics == trial.metrics
        with pytest.raises(RuntimeError, match="already in use"), deep.extended():
            pass
    assert dynamics.integrator() is native


def test_published_limits(deep):
    path = deep.nominal.OUT
    if not path.is_file() or not (deep.study.DATA / "manifest.json").is_file():
        pytest.skip("Requires completed study")
    plan = deep.study.Plan.load()
    build, prior = deep.study.read(plan)
    data = json.loads(path.read_bytes())
    meta = deep.initial(plan, build)
    parts = (plan, meta, prior, data["extension"], data["short"])
    checks = data["checks"]
    assert data == deep.report(*parts, checks)
    assert set(data["results"]) == {"101", "121"}
    assert all(row[-1]["dt_fs"] == deep.FINE for row in data["results"].values())
    checks[0]["pitches"][0]["step"] = -1
    with pytest.raises(ValueError, match="Peak trace"):
        deep.report(*parts, checks)
    with pytest.raises(ValueError):
        deep.report(*parts, checks[1:])
