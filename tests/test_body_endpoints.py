"""Exercise the preselected stiffness comparison on known controls."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import check_bodies

    return check_bodies


def trials(study, k="ring"):
    _, _, controls, prior = study.frozen()
    before = prior["results"][k]["points"]
    after = controls[k]["points"]
    return [
        dict(angle_deg=p["angle_deg"], initial=p, refined=r)
        for p, r in zip(before, after, strict=True)
    ]


def test_known_cases(study):
    draws, base, controls, prior = study.frozen()
    a = study.initial.fixture(study.c.recover(base, "reference")[1])
    for k in study.initial.CASES:
        d = study.assess(trials(study, k))
        assert d["initial"] == prior["results"][k]["stiffness"]
        assert d["final"] == controls[k]["stiffness"]
        b = study.initial.fixture(study.c.recover(draws, k)[1])
        assert study.supports(a) == study.supports(b)


def test_no_picking_endpoints(study):
    rows = trials(study)
    with pytest.raises(ValueError, match="angles"):
        study.assess(rows[1:])
    bad = copy.deepcopy(rows)
    bad[1]["refined"]["valid"] = False
    with pytest.raises(ValueError, match="Contradictory"):
        study.assess(bad)
    bad[1]["refined"]["final_contacts"]["lost_bonds"] = 1
    assert [r["valid"] for r in study.assess(bad)["final"]] == [False, True]
    rows[-1] = {"angle_deg": 0.2, "error": "test failure"}
    assert study.assess(rows) == dict(initial=None, final=None)


def test_mass_and_stiffness(study):
    d, _, q, _ = study.frozen()

    def run(slopes, mass=None):
        return study.compare(
            slopes, d["ring"] if mass is None else dict(pair_mDa=mass), d["reference"], q, "ring"
        )

    assert run(None) == {"status": "unresolved"}
    assert run(q["ring"]["stiffness"])["status"] == "below"
    s = copy.deepcopy(q["reference"]["stiffness"])
    assert run(s)["status"] == "met"
    with pytest.raises(ValueError, match="mass"):
        run(s, d["reference"]["pair_mDa"])
    s[-1]["valid"] = False
    assert run(s) == {"status": "unresolved"}
    s[-1]["valid"] = True
    s[0]["torque_eV_per_rad2"] *= 0.799
    assert run(s)["status"] == "below"


def test_spring_selected_measurements(study):
    import json

    d = json.loads(Path("reports/body-endpoints.json").read_bytes())
    assert study.run(None, d) == d
    assert d["designs"] == study.PIN
    for k in study.NAMES:
        r = d["results"][k]
        assert len(r["trials"]) == 5
        if r["verdict"]["status"] != "unresolved":
            assert all(p["refined"]["valid"] for p in r["trials"])
            assert all(p["valid"] for p in r["stiffness"]["final"])
    d["results"]["ring"]["verdict"] = {"status": "edited"}
    with pytest.raises(ValueError, match="Changed measurements"):
        study.run(None, d)
