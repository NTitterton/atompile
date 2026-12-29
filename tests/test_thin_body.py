"""Replay proposal ancestry and keep all paired H16 mass and stiffness decisions."""

from __future__ import annotations

from pathlib import Path

import pytest

from nanollm.workshop import body_topology as t


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import check_topology

    return check_topology


def test_proposals(check):
    d = check.selection()
    trace = check.search.load_history(Path("reports/body-paths.json.gz"))
    check.search.validate(d, trace)
    for arm in t.ARMS:
        for seed in t.SEEDS:
            choices = trace[arm][str(seed)]
            assert len(choices) == 512
            q = t.winner(choices)
            info = d["searches"][arm][str(seed)]["choice"]
            if q is None:
                assert info is None
                with pytest.raises(ValueError, match="No eligible"):
                    t.recover(d, arm, seed)
            else:
                assert info["path"][-1] == q["id"]
                a, b = t.recover(d, arm, seed)
                assert info["pair_mDa"] == t.c.mass(a.atoms) + t.c.mass(b.atoms)
            assert trace["fixed"][str(seed)][0] == trace["updated"][str(seed)][0]
    trace["updated"][str(t.SEEDS[0])][0]["parent"] = 100
    d["history_sha256"] = check.search.digest(t.c.encode(trace))
    with pytest.raises(ValueError, match="proposal"):
        check.search.validate(d, trace)


def test_five_angles_required(check):
    doc = dict(reference={"pair_mDa": 100}, proxy={"score_A2": 100.0})
    q = dict(carbon_sha256="test", pair_mDa=90, proxy={"score_A2": 97.0})

    def row(value, angle):
        return dict(valid=True, torque_eV_per_rad2=value, half_width_deg=angle)

    control = [row(100, 0.1), row(100, 0.2)]
    slopes = [row(80, 0.1), row(79, 0.2)]
    r = dict(carbon_sha256="test", stiffness=dict(final=slopes))
    assert check.decision(None, None, doc, control) == {"status": "missing"}
    assert check.decision(q, r, doc, control) == dict(
        status="met", mass=0.9, predicted=0.97, measured=[0.8, 0.79]
    )
    slopes[0]["torque_eV_per_rad2"] = 79.99
    assert check.decision(q, r, doc, control)["status"] == "below"
    slopes[1]["valid"] = False
    assert check.decision(q, r, doc, control)["status"] == "unresolved"
    q["pair_mDa"] = 91
    with pytest.raises(ValueError, match="mass"):
        check.decision(q, r, doc, control)


def test_paired_by_seed(check):
    a = dict(mass=0.897, predicted=0.6, measured=[0.6, 0.61])
    b = dict(mass=0.899, predicted=0.7, measured=[0.75, 0.76])
    d = {"fixed": {"3": a}, "updated": {"3": b}}
    diff = check.paired(d, 3)
    assert diff["mass"] == pytest.approx(0.002)
    assert diff["predicted"] == pytest.approx(0.1)
    assert diff["measured"] == pytest.approx([0.15, 0.15])
    d["fixed"]["3"] = {"status": "missing"}
    assert check.paired(d, 3) is None
