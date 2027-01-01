"""Across-wheel selection and drive credits for the split-path controls."""

from itertools import product

import pytest

from atompile import split_drive as p
from scripts.workshop import split_drive as run

s = p.s
NAME = "split-abcdef123456"


def test_fixed_panel():
    cfg = p.settings()
    doc = p.light.read(s.e.RESULT, cfg["sources"][str(s.e.RESULT)])
    ref = p.light.shortlist("evolved", cfg["sources"][str(s.e.RESULT)])
    assert ref["selected"] == cfg["reference"] == "grown-032"
    drawings = []
    for k in s.STARTS:
        d = doc["drawings"][k]
        _, details = run.assembly(k, d, (6589, 3506, 11425, p.light.MASS))
        drawings.append(details)
        assert (
            details["carbon_sha256"] == d["carbon_sha256"] and details["follower"] == d["follower"]
        )
    assert len({r["follower"] for r in drawings}) == 4
    assert all(r["box_A"] == drawings[0]["box_A"] for r in drawings)
    with pytest.raises(ValueError):
        run.assembly(k, d, s.formula(0))


def test_multiple_origins():
    tickets = {s.key(k, n): {m: "another" for m in s.NOMINEES} for k, n in s.groups()}
    with pytest.raises(ValueError):
        p.history(NAME, 1, tickets)
    tickets["grown-019-1"]["parent"] = NAME
    tickets["grown-019-1"]["initial"] = NAME
    tickets["grown-032-1"]["reference"] = NAME
    assert p.history(NAME, 1, tickets) == {
        "grown-019": ["parent", "initial"],
        "grown-032": ["reference"],
    }
    with pytest.raises(ValueError):
        p.history(NAME, 0, tickets)
    tickets["grown-032-0"]["reference"] = NAME
    with pytest.raises(ValueError):
        p.history(NAME, 1, tickets)
    tickets.pop("grown-032-0")
    with pytest.raises(ValueError):
        p.history(NAME, 1, tickets)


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
    for loss in s.OFFSETS:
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
    ref = run.drive.output("evolved")
    if not ref.exists():
        pytest.skip("Awaiting Light Drive")
    env = run.drive.environment(False)
    box, report, values = run.baseline(env, p.settings(), run.digest(ref))
    assert box["name"] == "grown-032" and report["static"] == 6 and len(values) == 32


def test_replay_end_to_end():
    if not p.OUT.exists() and not p.RAW.exists():
        pytest.skip("Awaiting split drive")
    doc = p.light.read(p.OUT, run.digest(p.OUT))
    assert doc["recorded"] == doc["repeated"] == len(doc["panel"]["measure"]) * 64
    assert doc["reused"] == 64 and "grown-032" not in doc["results"]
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
