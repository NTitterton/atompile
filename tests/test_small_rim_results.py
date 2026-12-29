"""Reconstruct the minimum diameter and elastic qualification from the public records."""

import gzip
import json
from collections import Counter
from pathlib import Path

from atompile import small_rim as grade
from atompile.fetch import digest
from nanollm.workshop import small_rim as d


def test_qualifications():
    plan = d.read(d.PLAN)
    drawings = grade.validate(d.settings(), plan)
    log = d.read(d.CYCLES)
    report = d.read(d.AUDIT)
    assert digest(d.PLAN) == log["plan"] == report["plan"]
    assert digest(d.CYCLES) == report["cycles"]
    fixture = d.read(Path("configs/compliance.json"))
    with gzip.open(d.TRACES, "rb") as f:
        trials = json.load(f)
    assert set(trials) == set(report["drawings"]) == set(log["judgments"])
    assert len(trials) == 36
    count = 0
    for key, trial in trials.items():
        entry = grade.elastic.assess(fixture, trial)
        assert entry == log["judgments"][key]
        assert entry["invalid"] == []
        values = entry["loaded_mdeg"]
        assert len(values) == 4
        assert max(entry["return_mdeg"]) < 0.001
        assert max(entry["return_site_A"]) < 0.00003
        body = drawings[key]["name"]
        if body == "reference":
            assert max(values) < 20
        elif body.endswith("-434"):
            assert min(values) > 40
        else:
            assert 20 < min(values) <= max(values) < 40
        for reading in trial["readings"]:
            assert reading["contacts"]["lost_bonds"] == 0
            assert reading["contacts"]["inner"] == 0
            count += drawings[key]["follower_atoms"]
    assert count == report["atom_records"] == 3214188
    assert log["points"] == report["points"] == 324
    assert report["maximum_fd_error_pN_nm"] < 0.149


def test_lightest_among_minimum_diameter_cycles():
    drawings = d.read(d.PLAN)["drawings"]
    passed = [
        drawings[k] for k, v in d.read(d.CYCLES)["judgments"].items() if v["status"] == "passed"
    ]
    assert Counter(t["name"] for t in passed) == {"ring": 9, "240317-refresh-296": 9}
    assert sum(90 in t["mass_limits"] for t in passed) == 12
    best = min(passed, key=lambda q: q["mass_mDa"])
    assert best == drawings["975.240317-refresh-296"]
    assert len(best["deleted_intact_ids"]) == 1744
    assert len(drawings["975.240317-refresh-434"]["deleted_intact_ids"]) == 1878
    assert best["mass_mDa"] == 113904304
    assert best["follower_atoms"] + best["driver_atoms"] == 13624
    assert round(best["diameters_A"][1] / 10, 4) == 10.4155
