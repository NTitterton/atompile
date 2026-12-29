"""A drawing selected twice still counts only once as a physical result."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from atompile import path_results as score
from atompile.fetch import digest
from nanollm.workshop import path_search as search


@pytest.fixture
def candidates():
    bodies = {"x": 130000000, "y": 121000000, "z": 121000000}
    return dict(
        roster={k: dict(mass_mDa=v) for k, v in bodies.items()},
        nominees={
            k: dict(mass_mDa=v, carbon_sha256=k, k_A2=[250 if k == "x" else 205, 280, 270, 260])
            for k, v in bodies.items()
        },
        rotated_A2={k: [225] * 4 for k in bodies},
        slots={
            "ring": {str(p): dict(tag="x") if p <= 4 else None for p in score.TARGETS},
            "free": {str(p): dict(tag="z" if p == 10 else "y") for p in score.TARGETS},
        },
    )


def test_budget_errors(candidates):
    score.verify(candidates)
    candidates["slots"]["ring"]["6"] = dict(tag="x")
    with pytest.raises(ValueError, match="mass"):
        score.verify(candidates)
    candidates["slots"]["ring"]["6"] = None
    candidates["slots"]["ring"]["8"] = dict(tag="z")
    with pytest.raises(ValueError, match="nested"):
        score.verify(candidates)
    candidates["slots"]["ring"].pop("8")
    with pytest.raises(ValueError, match="Missing"):
        score.verify(candidates)


def test_checks(candidates):
    candidates["rotated_A2"]["y"][1] = float("nan")
    with pytest.raises(ValueError, match="positive"):
        score.verify(candidates)
    candidates["rotated_A2"]["y"] = [123] * 3
    with pytest.raises(ValueError, match="positive"):
        score.verify(candidates)
    candidates["rotated_A2"].pop("z")
    with pytest.raises(ValueError, match="Incomplete"):
        score.verify(candidates)


def test_misses(candidates):
    failed = dict(failure="stopped", record=None, audit=None)
    entries = {
        k: dict(
            zero=failed, loads={f"{p}.{v}": dict(**failed, release=None) for p, v in score.op.CASES}
        )
        for k in candidates["roster"]
    }
    fields = {k: dict(shares=score.op.layout(k)) for k in score.op.GROUPS}
    doc = score.report(candidates, entries, fields, {})
    assert doc["passes"] == 0 and doc["loaded"]["tests"] == 30
    assert doc["methods"]["ring"]["unique"] == 1
    assert doc["methods"]["ring"]["mass_mDa"] is None
    assert doc["methods"]["free"]["lightest"] == []
    assert doc["free_minus_ring"]["6"] is None
    assert doc["free_minus_ring"]["2"]["displacement_mdeg"] is None
    assert doc["free_minus_ring"]["4"]["mass_mDa"] == -9000000
    entries.pop("y")
    with pytest.raises(ValueError, match="Missing"):
        score.report(candidates, entries, fields, {})


def test_ties(candidates):
    scores = {k: dict(**v, main={"passed": True}) for k, v in candidates["roster"].items()}
    best = score.best(["y", "z", "x", "x", "y"], scores)
    assert best["unique"] == 3 and best["successes"] == 3
    assert best["lightest"] == ["y", "z"] and best["mass_mDa"] == 121000000
    assert best["saving_percent"] == pytest.approx(100 * (1 - 121000000 / score.REFERENCE))
    assert score.best([], scores)["saving_percent"] is None


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import path_trials

    return path_trials


def test_method_identity(lab):
    lab.design.evidence()
    assert score.TARGETS == lab.s.BUDGETS and score.METHODS == lab.s.ARMS
    assert score.REFERENCE == lab.s.MASS
    assert len(lab.op.api.CASES) == 10


@pytest.mark.skipif(not search.PLAN.exists(), reason="Nominations pending")
def test_frozen_shapes(lab):
    pin = digest(search.PLAN)
    q = lab.design.locked(pin)
    score.verify(q)
    gears = lab.recovery(q, pin, lab.op.locked(search.OLD))
    assert len(gears) == len(q["nominees"]) and len(gears) <= 10


@pytest.mark.skipif(not search.RESULT.exists(), reason="Waiting for final checks")
def test_final(lab):
    pin = digest(search.PLAN)
    q = lab.design.locked(pin)
    parent = lab.op.locked(search.OLD)
    entries = lab.op.archive(search.RAW, None, False)
    result = lab.summary(q, pin, parent, entries)
    assert result == json.loads(search.RESULT.read_bytes())
    assert result["loaded"]["tests"] == 10 * len(entries)
    for row in result["gears"].values():
        assert row["main"]["passed"] == (row["passing_pairs"] == 4)
