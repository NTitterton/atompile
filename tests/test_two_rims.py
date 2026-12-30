"""Known controls, omitted masks and the held-out predictions in Two Rims."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from atompile import two_rims as q
from nanollm.workshop import two_rims as t


def test_decision():
    assert q.joint(["passed", "passed"]) == "passed"
    assert q.joint(["failed", "passed"]) == "failed"
    assert q.joint(["failed", "unresolved"]) == "unresolved"
    for bad in ([], ["failed"], ["failed", "unobserved"]):
        with pytest.raises(ValueError):
            q.joint(bad)


def test_conditional_winner_and_ties():
    rows = {
        "975." + name: dict(mass_mDa=mass, balanced=ok, mask=975)
        for name, mass, ok in [
            ("ring", 920, False),
            ("a", 850, False),
            ("b", 875, True),
            ("c", 875, True),
            ("d", 800, True),
        ]
    }
    spec = dict(reference_mDa=1000, budgets_per_mille=[850, 875, 900])
    future = {k: dict(joint=True) for k in rows if k != "975.ring"}
    results = dict.fromkeys(rows, "passed")
    results["975.d"] = "unresolved"
    main = q.rank(rows, spec, future, results, 975, balanced=False)
    assert main["budgets"]["850"]["lightest"] == ["975.a"]
    assert main["forecast"]["correct"] == 3 and not main["forecast"]["selected_passed"]
    assert main["ring_passed"] and len(main["lighter_than_ring"]) == 3
    limited = q.rank(rows, spec, future, results, 975, balanced=True)
    assert not limited["ring_passed"] and limited["minimum_mDa"] == 875
    assert limited["lightest"] == ["975.b", "975.c"]
    assert not limited["budgets"]["850"]["qualifiers"]
    assert limited["budgets"]["875"]["lightest"] == limited["lightest"]


@pytest.fixture(scope="module")
def known():
    cfg = t.d.read(Path("configs/compliance.json"))
    return cfg, *t.plan(cfg)


def test_prior(known):
    cfg, spec, plan, parts, controls = known
    assert len(parts) == 23 and len(controls) == 17 and len(plan["order"]) == 46
    assert len({tuple(v) for v in plan["order"]}) == 46
    assert plan["stops"] == {"975.240319-refresh-160": "imbalance"}
    for uid, part in parts.items():
        r = plan["drawings"][uid]
        assert t.d.f.signature(part) == r["follower"]
        if uid.startswith("975."):
            parent = plan["drawings"]["963." + r["body"]]
            assert parent["mass_mDa"] - r["mass_mDa"] == 1_249_824
            assert parent["intact_sha256"] == r["intact_sha256"]
            assert parent["diameter_A"] > r["diameter_A"]
    forecast = plan["forecast"]
    assert forecast["ratio"] == pytest.approx(1.131335354633046)
    answers = forecast["answers"]
    assert len(answers) == 19 and sum(r["joint"] for r in answers.values()) == 17
    assert not any(("morse", k) in controls for k in answers)
    assert set(spec["exposed"]) == {"ring", "240317-refresh-296"}
    for mask in q.MASKS:
        for strict in (False, True):
            result = q.eligible(
                plan["drawings"],
                [
                    k
                    for k, v in answers.items()
                    if v["joint"]
                    and plan["drawings"][k]["mask"] == mask
                    and (not strict or plan["drawings"][k]["balanced"])
                ],
            )
            assert result["lightest"] == [f"{mask}.240317-refresh-506"]


def test_matched_scores(known):
    cfg, spec, plan, parts, controls = known
    one = controls["original", "963.ring"]
    mock = {field: dict.fromkeys(parts, one) for field in q.FIELDS}
    saved = q.score(cfg, spec, plan, mock)
    assert saved["states"] == 414 and len(saved["by_size"]) == 11
    assert all(v == "passed" for v in saved["labels"].values())
    mock["morse"]["963.ring"] = dict(failure="failed", readings=one["readings"][:1])
    broken = q.score(cfg, spec, plan, mock)
    assert broken["labels"]["963.ring"] == "unresolved"
    assert not broken["by_size"]["ring"]["morse"]["comparable"]
    del mock["morse"]["975.ring"]
    with pytest.raises(ValueError, match="Incomplete"):
        q.score(cfg, spec, plan, mock)


def test_control_changes(known, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import two_rims as cli

    for trial in known[-1].values():
        assert cli.control(trial, deepcopy(trial)) == trial
        bad = deepcopy(trial)
        bad["readings"][1]["angle_mdeg"] += 1e-8
        with pytest.raises(ValueError):
            cli.control(bad, trial)


def test_reports(known):
    if not t.RESULT.exists():
        pytest.skip("Waiting for the measured cycles")
    cfg, spec, plan, _, _ = known
    source = t.compressed(t.RAW, 12_000_000)
    summary = t.d.read(t.RESULT)
    assert summary["plan"] == t.digest(t.PLAN)
    assert summary["trials"] == t.digest(t.RAW)
    assert summary["audit"] == t.digest(t.AUDIT)
    assert all(summary[k] == v for k, v in q.score(cfg, spec, plan, source).items())


def test_replay_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import replay_two_rims as replay

    trials = {"morse": {}, "original": {}}
    restored = replay.order(trials)
    assert list(restored) == list(q.FIELDS) and restored == trials
    with pytest.raises(ValueError, match="force models"):
        replay.order(dict(**trials, extra={}))
    with pytest.raises(ValueError, match="force models"):
        replay.order({"original": {}})
