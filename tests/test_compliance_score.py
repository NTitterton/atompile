"""A range is different from maximizing stiffness. Require each release to return."""

import json
from pathlib import Path

import pytest

from atompile import compliance as score


@pytest.fixture
def task():
    cfg = json.loads(Path("configs/compliance.json").read_bytes())
    data = [
        dict(
            index=i,
            load_pN_nm=load,
            angle_mdeg=-60.0 + load * 0.03,
            max_departure_A=0.06 if load else 0.0,
            holding_pN_nm=load,
            mobile_norm_eV_A=0.0,
            net_torque_eV_rad=0.0,
            net_force_eV_A=0.0,
            repeat_force_eV_A=0.0,
            repeat_energy_eV=0.0,
            contacts=dict(inner=0, lost_bonds=0),
        )
        for i, load in enumerate(cfg["load_pN_nm"])
    ]
    return cfg, data


def test_measured_relative_to_unloaded(task):
    cfg, data = task
    result = score.assess(cfg, data)
    assert result["status"] == "passed"
    assert result["loaded_mdeg"] == [30.0] * 4
    assert result["return_mdeg"] == result["return_site_A"] == [0.0] * 4
    data[1]["angle_mdeg"] = -40
    data[3]["angle_mdeg"] = -100
    data[4]["max_departure_A"] = 0.001
    assert score.assess(cfg, data)["status"] == "passed"
    data[8]["max_departure_A"] = 0.0011
    data[6]["angle_mdeg"] -= 0.21
    data[5]["angle_mdeg"] += 11
    data[7]["angle_mdeg"] = -30
    data[2]["contacts"]["inner"] = 1
    q = score.assess(cfg, data)
    assert q["status"] == "failed"
    assert q["failed"] == [
        [2, "inner"],
        [5, "deflection"],
        [6, "rotation"],
        [7, "deflection"],
        [8, "site"],
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("mobile_norm_eV_A", 3e-5),
        ("holding_pN_nm", 999.8),
        ("net_force_eV_A", 0.001),
        ("repeat_force_eV_A", 3e-6),
        ("repeat_energy_eV", 3e-6),
        ("net_torque_eV_rad", 1.1e-5),
        ("angle_mdeg", 500),
    ],
)
def test_failed_measurement_is_unresolved(task, field, value):
    cfg, data = task
    data[1][field] = value
    assert score.assess(cfg, data)["status"] == "unresolved"
    data[1][field] = float("nan")
    with pytest.raises(ValueError):
        score.assess(cfg, data)


def test_incomplete_loading(task):
    cfg, rows = task
    for bad in [rows[:-1], list(reversed(rows)), rows * 2]:
        with pytest.raises(ValueError, match="schedule"):
            score.assess(cfg, bad)
    rows[0]["max_departure_A"] = 0.01
    with pytest.raises(ValueError, match="initial"):
        score.assess(cfg, rows)


def test_mass_ties_and_null(task):
    cfg, _ = task
    a, b, c = cfg["bodies"][:3]
    cfg["bodies"] = [a, b, c]
    plan = dict(
        drawings={
            a: dict(mass_mDa=100, budgets=[100]),
            b: dict(mass_mDa=90, budgets=[90, 100]),
            c: dict(mass_mDa=90, budgets=[90, 100]),
        }
    )
    d = {k: dict(status="passed") for k in cfg["bodies"]}
    assert score.leaders(cfg, plan, d)["100"]["lightest"]["body"] == b
    d[b]["status"] = "failed"
    d[c]["status"] = "unresolved"
    q = score.leaders(cfg, plan, d)
    assert q["90"]["lightest"] is None
    assert q["100"]["lightest"]["body"] == a
    assert q["90"]["counts"] == dict(passed=0, failed=1, unresolved=1)
    del d[b]
    with pytest.raises(ValueError, match="Missing"):
        score.leaders(cfg, plan, d)
