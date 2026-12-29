"""Rebuild all 30 decisions from the 25 verified sets of force measurements."""

import json
from pathlib import Path

import pytest

from atompile import regrow_results as s
from atompile.fetch import digest


def load(name):
    return json.loads(Path("reports", name + ".json").read_bytes())


def test_final_measurements():
    choices = load("regrow-choices")
    loads = load("regrow")
    result = load("regrow-results")
    for key, name in (
        ("choices", "regrow-choices"),
        ("loads", "regrow"),
        ("audit", "regrow-audit"),
        ("replay", "regrow-replay"),
    ):
        assert result[key] == digest(Path("reports", name + ".json"))
    assert result["distinct"] == 25
    assert result["status"] == {"failed": 25}
    for k, v in s.grade(choices, loads["judgments"]).items():
        assert result[k] == v
    assert result["primary"]["joint"]["neither"] == 6
    assert result["reward"]["joint"]["neither"] == 6


def test_recovery_and_deflection():
    obs = load("regrow")["judgments"]
    assert len(obs) == 25
    for v in obs.values():
        assert v["failed"] == [[j, "deflection"] for j in (1, 3, 5, 7)]
        assert not v["invalid"]
        assert min(v["loaded_mdeg"]) > 40.32
        assert max(v["return_mdeg"]) < 0.00132
        assert max(v["return_site_A"]) < 0.000017
    assert load("regrow-audit")["atom_records"] == 2060568


def test_nearest_to_requirement():
    doc = load("regrow-results")
    for uid, minimum in zip(s.m.STARTS, (40.4066893342, 44.5874549639), strict=True):
        items = [d for d in doc["paths"].values() if d["source"] == uid]
        best = min(items, key=lambda q: q["maximum_mdeg"])
        assert best["policy"] == "2731504-supervised"
        assert best["maximum_mdeg"] == pytest.approx(minimum, abs=1e-8)
        assert best["status"] == "failed"
