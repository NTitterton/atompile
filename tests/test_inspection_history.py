"""Pin the pre-study comparison separately from the new test set."""

import json
from pathlib import Path

import pytest

from atompile import inspection_history as h
from atompile.fetch import digest


def test_historical_groups_are_final():
    assert digest(h.old.PLAN) == h.PLAN and digest(h.p.REPORT) == h.REPORT
    for split, (pin, sha) in h.SOURCES.items():
        p = h.old.OUT[split]
        assert digest(p) == pin and digest(p.with_name(p.name + ".gz")) == sha


def test_development_result():
    if not h.OUT.exists():
        pytest.skip("Await the historical comparison")
    data = json.loads(h.OUT.read_bytes())
    assert data["limits"] == "development"
    assert data["pilot"] == digest(Path(h.__file__))
    assert data["code"][h.rules.__name__] == digest(Path(h.rules.__file__))
    assert data["training"]["strict_wins"] == 591
    assert data["evaluation"]["strict_wins"] == 2330
    assert data["evaluation"]["any_loss"] == 95775
    assert data["evaluation"]["proposals"] == 98304
    cases = data["evaluation"]["classes"]
    assert sum(row["broken"] for row in cases) == 455293
    assert sum(row["eligible"] for row in cases) == 216224
    assert data["estimates"]["conditional"]["caught"] == 47876
    assert data["estimates"]["without_action"]["caught"] == 18758
    assert data["pooling"][4] == dict(pooled_weight=20, caught=48837)
    assert data["binary"]["rows"][1]["caught"][3] == 50434
    for entry in data["estimates"].values():
        assert sum(entry["openings"]) == sum(entry["conditions"]) == 98304
    assert data["uniform_rate"] == pytest.approx(0.04408562955232, abs=1e-12)
