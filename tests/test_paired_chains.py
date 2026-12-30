"""Protect the selection of all six matched repairs and resolved comparisons."""

import itertools
from pathlib import Path

import pytest


def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import paired_chains as m

    return m


def test_all_equal_mass_known_responses(monkeypatch):
    m = study(monkeypatch)
    cfg, plan, known = m.prepare()
    assert len(m.CASES) == 30
    assert sorted(known) == ["AB", "AC", "AD", "BC", "BD", "CD"]
    assert len({v["carbon_sha256"] for v in plan["drawings"].values()}) == 6
    assert {v["mass_mDa"] for v in plan["drawings"].values()} == {113662578}
    with pytest.raises(ValueError):
        m.mask("AE")
    assert len(cfg["load_pN_nm"]) == 9
    controls = {k: m.grading.describe(cfg, trial) for k, (_, trial) in known.items()}
    assert all(controls[k] == v["previous"] for k, v in plan["drawings"].items())
    assert 39.913 < controls["CD"]["peak_mdeg"] < 39.914
    assert all(v["peak_mdeg"] > 40 for k, v in controls.items() if k != "CD")
    params = m.fields.settings()
    assert len(params["parameters"]) == 3
    if m.PLAN.is_file():
        assert m.d.read(m.PLAN) == plan


def test_pairs_omit_unresolved_and_separate_ties(monkeypatch):
    m = study(monkeypatch)

    def row(x):
        return dict(grade=dict(status="unresolved" if x is None else "failed"), peak_mdeg=x)

    stats = {f: {k: row(i) for i, k in enumerate(m.LABELS)} for f in m.grading.MODES}
    assert len(m.order(stats)["ranked"]["original"]) == 6
    second = stats["morse"]
    second["AB"] = row(1)
    second["AC"] = row(1)
    second["AD"] = row(None)
    second["CD"] = row(-1)
    result = m.order(stats)
    assert result["ties"] == [["AB", "AC"]]
    assert result["ranked"]["morse"] == ["CD", "AB", "AC", "BC", "BD"]
    assert result["pairs"] == 10 and len(result["reversals"]) == 4
    assert all("AD" not in p for p in result["reversals"])
    assert sum("CD" in pair for pair in itertools.combinations(result["comparable"], 2)) == 4


def test_saved_cycles(monkeypatch):
    m = study(monkeypatch)
    if not any(p.exists() for p in (m.RAW, m.AUDIT, m.RESULT)):
        pytest.skip("Awaiting both force runs and their audit")
    pin = m.digest(m.PLAN)
    cfg, plan, known = m.prepare(pin)
    trials = m.m.reference.read(m.RAW)
    audit = m.read(m.AUDIT.parent, m.AUDIT.name)
    expected = m.summary(pin, cfg, plan, known, trials, audit)
    assert expected == m.d.read(m.RESULT)
    assert expected["leaders"]["original"]["qualifiers"] == ["CD"]
    assert expected["primary"] == (
        expected["drawings"]["morse"]["CD"]["grade"]["status"] == "passed"
    )
    assert expected["totals"]["morse"]["unresolved"] == 6
    assert expected["order"]["pairs"] == 0
    assert expected["totals"]["without_torsion"]["failed"] == 6
    for trial in expected["drawings"]["morse"].values():
        assert trial["peak_mdeg"] is None and [0, "angle bound"] in trial["grade"]["invalid"]
    trials["original"]["CD"]["readings"][0]["energy_eV"] += 0.01
    with pytest.raises(ValueError, match="control"):
        m.summary(pin, cfg, plan, known, trials, audit)
