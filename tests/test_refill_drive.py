"""Across-wheel selection and drive credits for the two-atoms controls."""

from itertools import product

import pytest

from atompile import refill_drive as p
from scripts.workshop import refill_drive as run

s = p.s
NAME = "refill-abcdef123456"


def test_fixed_panel():
    cfg = p.settings()
    doc = p.light.read(p.prior.s.RESULT, cfg["sources"][str(p.prior.s.RESULT)])
    drawing = doc["drawings"][p.REFERENCE]
    _, info = run.assembly(p.REFERENCE, drawing, p.prior.s.formula(1))
    assert info["mass_mDa"] == p.MASS == 121984124 and info["follower"] == drawing["follower"]
    with pytest.raises(ValueError):
        run.assembly(p.REFERENCE, drawing, s.formula("add-1"))


def test_repeated_nomination():
    tickets = {k: dict.fromkeys(p.METHODS, "another") for k in s.GROUPS}
    assert p.history(NAME, "restore", tickets) == {s.START: []}
    with pytest.raises(ValueError):
        p.history(NAME, "add-3", tickets)
    tickets["add-1"].update(league=NAME, spring=NAME)
    assert p.history(NAME, "add-1", tickets) == {s.START: ["spring", "league"]}
    with pytest.raises(ValueError):
        p.history(NAME, "restore", tickets)
    tickets["restore"]["base"] = NAME
    with pytest.raises(ValueError):
        p.history(NAME, "add-1", tickets)
    del tickets["add-1"]
    with pytest.raises(ValueError):
        p.history(NAME, "restore", tickets)


def marks(name):
    return {
        (*key, d): dict(
            ok=True,
            first=True,
            steps=36,
            controller_steps=9,
            rejected=[],
            work_eV=12 + (key[-1] == "5fs"),
            uniform_eV=8,
            supply_eV=15,
            torque_pN_nm=860,
        )
        for key, d in product(p.light.layout(name), p.drive.DIRECTIONS)
    }


def test_drive_weights():
    for group in s.GROUPS:
        mass = s.formula(group)[-1]
        row = dict(nominal_pN_nm=1070, mass_mDa=mass, successes=8, returned=8, passed=True)
        runs = marks(NAME)
        y = p.summarize(NAME, row, runs)
        assert y["joint_pass"] and y["motion"]["mean_eV_per_kDa"] == 12e6 / mass
        with pytest.raises(ValueError):
            p.summarize(NAME, dict(row, successes=7, passed=False), runs)
        k = next(iter(runs))
        runs[k].update(ok=False, first_failure=2, rejected=["clearance"])
        z = p.summarize(NAME, row, runs)
        assert not z["joint_pass"] and z["motion"]["passing"] == 31 and z["motion"]["first"] == 32
        assert z["motion"]["mean_eV_per_kDa"] == 31 * 12e6 / 32 / mass
        assert len(z["motion"]["disagreements"]) == 1
        for wrong in (
            dict(row, mass_mDa=mass + 1),
            dict(row, nominal_pN_nm=925),
            dict(row, passed=False),
        ):
            with pytest.raises(ValueError):
                p.summarize(NAME, wrong, runs)
        del runs[k]
        with pytest.raises(ValueError):
            p.summarize(NAME, row, runs)


def test_control_is_an_existing_measurement():
    cfg = p.settings()
    pin = cfg["sources"][str(p.prior.OUT)]
    with pytest.raises(ValueError):
        run.baseline(False, cfg, "0" * 64)
    _, box, report, values = run.baseline(False, cfg, pin)
    assert box["name"] == p.REFERENCE and report["static"] == 8 and report["joint_pass"]
    assert report["mass_mDa"] == p.MASS and len(values) == 32


def test_replay_end_to_end():
    if not p.OUT.exists() and not p.RAW.exists():
        pytest.skip("Conditional on a static success")
    doc = p.light.read(p.OUT, run.digest(p.OUT))
    assert doc["recorded"] == doc["repeated"] == 64
    assert doc["reused"] == 64 and p.REFERENCE not in doc["results"]
    run.main(
        [
            "check",
            "--source",
            doc["source"],
            "--reference",
            doc["reference"],
            "--sha256",
            run.digest(p.OUT),
        ]
    )


def test_cannot_skip_service_or_reuse_diagnostic(monkeypatch):
    tickets = {k: dict.fromkeys(p.METHODS, "other") for k in s.GROUPS}
    job = {"group": "restore"}
    selected = dict(
        selected=NAME, all_eight=[NAME], by_design={NAME: dict(successes=8, carbon_sha256="1" * 64)}
    )
    doc = dict(decision=selected, drawings={}, results={})
    picks = dict(tickets=tickets, jobs={NAME: job}, complete=[NAME])
    monkeypatch.setattr(p.force, "grade", lambda *a: selected)
    board = p.panel(picks, doc, p.REFERENCE)
    assert board["measure"] == [NAME] and board["parents"] == {s.START: []}
    with pytest.raises(ValueError):
        p.panel(picks, doc, s.START)
    selected["all_eight"] = []
    with pytest.raises(ValueError):
        p.panel(picks, doc, p.REFERENCE)
    selected["selected"] = None
    with pytest.raises(ValueError):
        p.panel(picks, doc, p.REFERENCE)
