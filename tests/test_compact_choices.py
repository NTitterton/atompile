"""Bitwise score equality, conditional entry and physical reversal on the fixed tasks."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import compact_choices as study
from atompile.fetch import digest


def test_alignment():
    groups = [dict(view=view, part=j) for view in study.s.VIEWS for j in range(2)]
    one = {}
    for i in range(len(groups)):
        key = i if i < 6 else i - 4
        one[str(i)] = dict(prefix=dict(sha256=str(i) * 64, aligned=str(key) * 64))
    checks = dict(forward=one, reverse=deepcopy(one))
    assert study.aligned(checks, groups) == [True, True]
    one["6"]["prefix"]["aligned"] = "a" * 64
    with pytest.raises(ValueError, match="two passes"):
        study.aligned(checks, groups)
    checks["reverse"] = deepcopy(one)
    assert study.aligned(checks, groups) == [False, True]
    for values in checks.values():
        values["2"]["prefix"]["aligned"] = "a" * 64
    with pytest.raises(ValueError, match="Only restore"):
        study.aligned(checks, groups)


def test_exact_score_rule_is_not_a_vote():
    values = {k: np.zeros((1920, 32), np.float32) for k in study.PLAYERS}
    raw = study.previous.reverse_scores(values)
    decisions = {
        r: {
            k: dict(identical=480, other_changes=0, changed=480, tie_only=480)
            for k in study.previous.TEAMS
        }
        for r in study.p.ROLES
    }
    evidence = dict(raw=raw, decisions=decisions)
    assert study.assess(evidence)
    values["base"][1440, 0] = -0.0
    diff = study.previous.reverse_scores(values)
    assert diff["changed"] == 0 and diff["bit_changes"] == 1
    assert not study.assess(dict(raw=diff, decisions=decisions))
    with pytest.raises(ValueError):
        study.assess(dict(raw=dict(raw, scores=0)))
    decisions["designer"]["base"]["other_changes"] = 1
    with pytest.raises(ValueError, match="Inconsistent"):
        study.assess(evidence)


def test_protocol_refuses_other_training_and_failed_probe(monkeypatch):
    cfg = study.settings()
    assert cfg["readouts_per_traversal"] == 1167360
    with pytest.raises(ValueError, match="Separate Cuts"):
        study.require("0" * 64, "0" * 64)
    monkeypatch.setattr(study.d, "read", lambda *args: {})
    monkeypatch.setattr(study.probe, "check", lambda x: {"success": False})
    with pytest.raises(ValueError, match="passed compact"):
        study.require("0" * 64, cfg["sources"][str(study.s.FIT)])


def test_compact_choices():
    if not study.REPORT.exists() and not study.RAW.exists():
        pytest.skip("Conditional on the arithmetic check and trained-adapter readout")
    doc = study.locked(digest(study.REPORT))
    assert doc["raw"] == digest(study.RAW)
    assert doc["job"]["arithmetic"] == digest(study.probe.OUT)
    assert doc["job"]["fit"] == digest(study.s.FIT)
    assert doc["reversal"]["raw"]["scores"] == 291840
    assert doc["primary"] == (doc["reversal"]["raw"]["bit_changes"] == 0)
    assert len(doc["prefix_matches"]) == 2
