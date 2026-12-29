"""Synthetic services with known means, opposed failures and binding budgets."""

from __future__ import annotations

import math

import pytest

from atompile import brake as b
from atompile import five_loads as g

MOMENT = 80000000.0


def grid():
    spec = dict(
        pitches=16,
        pitch_ps=42,
        supply_cap_eV=80,
        bodies=["heavy", "light"],
        loads_pN_nm=[600, 900],
        panels={"coarse": 0.005, "fine": 0.00125},
        tooth_indices=[0],
        drivers=["speed", "torque"],
        conditions=["moving_forward", "cold_reverse"],
        mass_percent=[90, 100],
    )
    plan = dict(
        launches=32,
        drawings={
            "heavy": dict(moment_Da_A2=MOMENT, mass_mDa=100, budgets=[100]),
            "light": dict(moment_Da_A2=MOMENT, mass_mDa=90, budgets=[90, 100]),
        },
    )
    rows = []
    for panel, dt in spec["panels"].items():
        for body, i, tooth, drive, cond in g.keys(spec):
            cold = cond == "cold_reverse"
            sign = -1 if cold else 1
            load = spec["loads_pN_nm"][i] * sign
            duration = 42 * (16 + 0.5 * (drive == "speed" and cold))
            n = round(duration / dt)
            result = dict(
                status="completed",
                steps=n,
                dt_ps=dt,
                elapsed_ps=duration,
                admissible=True,
                positive_work_ev=60.0,
                delta_energy_ev=-1.0,
                load_work_ev=46.0,
            )
            if drive == "speed":
                result.update(
                    failed=[],
                    ratio_fraction=1.0,
                    requested_pitches=16,
                    pitch_ps=42,
                    cold_start=cold,
                    load_pn_nm=load,
                )
            else:
                throughput = 0.92 if panel == "fine" else 0.96
                result.update(
                    failures=[],
                    ratio_fraction=1.0,
                    throughput=throughput,
                    follower_turns=-sign * throughput,
                    requested_steps=n,
                    request=dict(loads=[load], start=tooth, pitch_ps=42),
                    follower_inertia_ev_ps2=MOMENT * b.DA_A2_TO_EV_PS2,
                    drag_ev_ps=abs(load) * 42 / b.EV_TO_PN_NM / b.PITCH_RAD,
                    cold=cold,
                    torque_pn_nm=load / 2,
                    pitches=16,
                )
            rows.append(dict(key=[panel, body, i, tooth, drive, cond], result=result))
    return spec, plan, rows


def test_both_directions_both_panels():
    spec, plan, rows = grid()
    score = g.report(spec, plan, rows)
    assert score == g.report(spec, plan, reversed(rows))
    spec["panels"] = dict(reversed(list(spec["panels"].items())))
    assert score == g.report(spec, plan, rows)
    both = score["both"]["budgets"]
    assert both["90"] == both["100"]
    winner = both["90"]["required"]
    assert winner["body"] == "light" and winner["load_pN_nm"] == 900
    assert winner["passing_both"] == winner["starts"] == 4
    assert winner["value_pN_nm"] == pytest.approx(900 * 0.92)
    assert score["speed"]["budgets"]["90"]["required"]["value_pN_nm"] == pytest.approx(
        900 * 16 / 16.5
    )
    assert score["both"]["comparisons"][0]["max_shared_input_eV"] == 61


def test_exact_cap_and_depletion():
    spec, plan, rows = grid()
    target = rows[-1]
    target["result"]["positive_work_ev"] = 79
    assert g.measure(target, spec, MOMENT)["ok"]
    target["result"]["positive_work_ev"] = math.nextafter(79.0, math.inf)
    v = g.measure(target, spec, MOMENT)
    assert v["passed"] and not v["ok"] and v["blocked"]
    both = g.report(spec, plan, rows)["both"]
    assert both["budgets"]["90"]["required"]["load_pN_nm"] == 600
    assert both["budgets"]["100"]["required"]["body"] == "heavy"
    assert both["budgets"]["90"]["diagnostic"]["load_pN_nm"] == 900
    one = both["comparisons"][-1]
    assert one["passing_both"] == 3 and one["guaranteed_pN_nm"] is None
    assert one["first_only"] == one["second_over_cap"] == 1
    assert one["second_only"] == one["first_over_cap"] == 0
    assert one["mean_with_zeros_pN_nm"] == pytest.approx(900 * (1 + 16 / 16.5 + 0.92) / 4)


def test_no_common_load():
    spec, plan, rows = grid()
    for r in rows:
        _, _, i, _, drive, _ = r["key"]
        if (drive == "speed") == (i == 0):
            r["result"]["admissible"] = False
            r["result"]["failures" if drive == "torque" else "failed"] = ["phase"]
    result = g.report(spec, plan, rows)
    assert result["speed"]["budgets"]["100"]["required"]["load_pN_nm"] == 900
    assert result["torque"]["budgets"]["100"]["required"]["load_pN_nm"] == 600
    assert result["both"]["budgets"]["100"]["required"] is None
    assert result["both"]["budgets"]["100"]["diagnostic"]["passing_both"] == 2


def test_distinct_starts_and_no_passing_starts():
    y = dict(ok=True, passed=True, blocked=False, mean_torque_pN_nm=80, power_nW=3, supply_eV=34)
    n = g.single(dict(admissible=False, status="collision", failures=["collision"]), MOMENT, 80)
    q = g.paired({0: y, 1: n}, {0: n, 1: y})
    assert q["first_only"] == q["second_only"] == 1
    assert q["passing_both"] == q["mean_with_zeros_pN_nm"] == 0
    assert q["min_shared_power_nW"] is q["max_shared_input_eV"] is None
    assert g.leaders([dict(q, mass_mDa=1, order=1, load_pN_nm=1)]) == dict(
        required=None, diagnostic=None
    )
    with pytest.raises(ValueError, match="Different starts"):
        g.paired({0: y}, {1: y})


@pytest.mark.parametrize("change", ("unexpected", "duplicate", "missing", "different", "mistyped"))
def test_grid_damage(change):
    spec, plan, rows = grid()
    if change == "unexpected":
        rows[0]["key"][0] = "third"
    elif change == "duplicate":
        rows.append(rows[0])
    elif change == "missing":
        rows.pop()
    elif change == "mistyped":
        rows[0]["key"][3] = False
    else:
        spec["loads_pN_nm"].append(900)
    with pytest.raises(ValueError):
        g.report(spec, plan, rows)


@pytest.mark.parametrize(
    "change",
    [
        {"positive_work_ev": -1.0},
        {"delta_energy_ev": math.inf},
        {"admissible": 1},
        {"status": "slipped"},
        {"failures": ["support"]},
        {"failures": None},
        {"dt_ps": 0.001},
        {"torque_pn_nm": 450},
        {"cold": False},
    ],
)
def test_invalid_readings(change):
    spec, _, rows = grid()
    rows[-1]["result"].update(change)
    with pytest.raises(ValueError):
        g.measure(rows[-1], spec, MOMENT)


def test_unseated_and_not_paired():
    spec, _, rows = grid()
    start = rows[0]
    start["result"] = dict(admissible=False, status="unseated", failed=["unseated"])
    m = g.measure(start, spec, MOMENT)
    assert not m["ok"] and m["supply_eV"] is m["mean_torque_pN_nm"] is None
    other = rows[1]
    other["result"]["load_pn_nm"] *= -1
    with pytest.raises(ValueError, match="speed"):
        g.measure(other, spec, MOMENT)


def test_ties():
    values = [
        dict(
            body=name,
            mass_mDa=mass,
            load_pN_nm=load,
            order=i,
            starts=4,
            passing_both=4,
            guaranteed_pN_nm=30.0,
        )
        for i, (name, mass) in enumerate((("a", 11), ("b", 10), ("c", 10)))
        for load in (50, 40)
    ]
    q = g.best(reversed(values), "guaranteed_pN_nm")
    assert q["body"] == "b" and q["load_pN_nm"] == 40
