"""Across-wheel selection and drive credits for the second-split controls."""

from itertools import product

import pytest

from atompile import second_drive as p
from scripts.workshop import second_drive as run

s = p.s
NAME = "second-abcdef123456"


def test_fixed_panel():
    cfg = p.settings()
    doc = p.light.read(s.s.RESULT, cfg["sources"][str(s.s.RESULT)])
    drawing = doc["drawings"][s.START]
    _, info = run.assembly(s.START, drawing, s.s.formula(1))
    assert info["mass_mDa"] == p.MASS == 121984124 and info["follower"] == drawing["follower"]
    with pytest.raises(ValueError):
        run.assembly(s.START, drawing, s.formula(7))


def test_repeated_nomination():
    tickets = {s.key(k, n): dict.fromkeys(p.METHODS, "another") for k, n in s.groups()}
    with pytest.raises(ValueError):
        p.history(NAME, 7, tickets)
    tickets["minus-7"].update(league=NAME, initial=NAME, spring=NAME)
    assert p.history(NAME, 7, tickets) == {s.START: ["spring", "initial", "league"]}
    with pytest.raises(ValueError):
        p.history(NAME, 10, tickets)
    tickets["minus-10"]["base"] = NAME
    with pytest.raises(ValueError):
        p.history(NAME, 7, tickets)
    del tickets["minus-10"]
    with pytest.raises(ValueError):
        p.history(NAME, 7, tickets)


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
    for loss in s.LOSSES:
        mass = s.formula(loss)[-1]
        row = dict(nominal_pN_nm=1070, mass_mDa=mass, successes=8, returned=8, passed=True)
        runs = marks(NAME)
        y = p.summarize(NAME, row, runs)
        assert y["joint_pass"] and y["motion"]["mean_eV_per_kDa"] == 12e6 / mass
        assert not p.summarize(NAME, dict(row, successes=7, passed=False), runs)["joint_pass"]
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
    assert box["name"] == s.START and report["static"] == 8 and report["joint_pass"]
    assert report["mass_mDa"] == p.MASS and len(values) == 32


def test_replay_end_to_end():
    if not p.OUT.exists() and not p.RAW.exists():
        pytest.skip("Awaiting second split drive")
    doc = p.light.read(p.OUT, run.digest(p.OUT))
    assert doc["recorded"] == doc["repeated"] == 64
    assert doc["reused"] == 64 and s.START not in doc["results"]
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
