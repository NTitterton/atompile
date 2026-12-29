"""Tripling the angle guard must not excuse torque or convergence errors."""

import math
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def diagnostic(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import angle_guard

    return angle_guard


def test_restore(diagnostic):
    g = diagnostic
    assert math.radians(0.5) == g.c.model.MAX_RADIANS
    with pytest.raises(ValueError, match="Unexpected original"), g.guard():
        assert math.radians(1.5) == g.c.model.MAX_RADIANS
        with g.guard():
            raise AssertionError
    assert math.radians(0.5) == g.c.model.MAX_RADIANS


def test_original(diagnostic):
    g = diagnostic
    old, jobs, cfg = g.base(False, g.FIRST)
    assert list(jobs) == ["spring-ring", "ring"]
    source = old["readings"]["spring-ring"]
    q = g.review(cfg, source)
    assert q["status"] == "unresolved"
    assert q["invalid"] == [[i, s] for i in [3, 7] for s in ("force", "torque")]
    # A synthetic rigid change of angular origin should not affect deflection.
    sample = deepcopy(old["readings"]["ring"])
    for r in sample:
        r["angle_mdeg"] -= 600
    assert g.c.score.assess(cfg, sample)["status"] == "unresolved"
    assert g.review(cfg, sample)["status"] == "passed"
    sample[1]["angle_mdeg"] = -1500
    assert [1, "angle bound"] in g.review(cfg, sample)["invalid"]
    assert g.review(cfg, sample)["status"] == "unresolved"
    assert g.selected(old, True) == ["spring-ring"]
    with pytest.raises(ValueError):
        g.base(False, "wrong")
