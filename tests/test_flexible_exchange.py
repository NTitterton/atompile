"""Physical votes, failure accounting, and stiffness separated from recovery."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import flexible_exchange as m


def test_cannot_appoint_an_unsubmitted_move():
    z = np.array([[5.0, 4.0, -20.0, -20.0], [-20.0, 4.0, -20.0, 6.0], [-20.0, 4.0, 7.0, -20.0]])
    assert z.sum(0).argmax() == 1
    result = m.vote(z)
    assert result["nominations"] == [0, 3, 2] and result["move"] == 2
    assert m.vote(np.eye(3))["move"] == 0
    z[2, 0] = 8
    assert m.vote(z)["move"] == 0
    z[0, 3] = -900
    assert m.vote(z)["move"] == 0
    z[2, 2] = np.nan
    for bad in (z, z[:2], np.zeros((3, 0)), np.ones((3, 4), dtype=np.float32)):
        with pytest.raises(ValueError):
            m.vote(bad)


def point(load):
    return dict(
        nominal_pN_nm=load,
        shift=load / 100000,
        energy_eV=0,
        axial_pN_nm=load,
        solver={"refine": {"finish": "tolerance"}},
        contacts={"inner": 0, "lost_bonds": 0},
    )


def trial():
    anchor = {str(k): m.flex.stiffness([point(t) for t in m.flex.LOADS], {}) for k in (0, 4)}
    loaded = {"zero": point(0), "arcs": {}}
    released = {}
    for j in (0, 4):
        rows = []
        for t in m.flex.LOADS[1:]:
            row = point(t)
            row["shift"] /= 1.003
            rows.append(row)
            audit = dict(
                delta_eV=0,
                delta_eV_A=0,
                change_eV=0,
                unloaded={"C": {"maximum_A": 0.0}, "H": {"maximum_A": 0.01}},
            )
            released[f"{j}.{t}"] = dict(audit=audit, record=point(0), failure=None)
        loaded["arcs"][str(j)] = dict(rows=rows)
    return anchor, [0, 4], loaded, released, {}, [3000] * 16


def test_in_both_senses_and_amplitudes():
    args = trial()
    result = m.decision(*args)
    assert result["passed"] and result["min_gain_ppm"] == pytest.approx(3000)
    miss = deepcopy(args)
    miss[3]["0.-500"]["audit"]["unloaded"]["H"]["maximum_A"] = 0.011
    other = m.decision(*miss)
    assert other["stiff"] and not other["passed"] and not other["returned"]
    miss[3]["0.-500"] = {"record": None, "audit": None, "failure": "stop"}
    assert not m.decision(*miss)["passed"]
    miss[3].pop("0.1000")
    with pytest.raises(ValueError):
        m.decision(*miss)
    weak = deepcopy(args)
    weak[2]["arcs"]["4"]["rows"][0] = point(500)
    out = m.decision(*weak)
    assert out["returned"] and out["spring_all"] and not out["stiff"]
    assert out["min_gain_ppm"] < 2000
    weak[2]["arcs"]["4"]["rows"][0]["contacts"]["inner"] = 1
    assert m.decision(*weak)["status"] == "damaged"
    weak[2]["arcs"]["4"]["rows"][0]["solver"]["refine"]["finish"] = "limit"
    assert m.decision(*weak)["status"] == "unresolved"


def test_footprint_and_no_replacement():
    arg = trial()
    ok = m.decision(*arg)
    fail = m.decision(arg[0], arg[1], None, None, {}, [m.t.FAILED] * 16)
    assert fail["status"] == "stopped" and not fail["passed"] and not fail["spring_both"]
    rows = [dict.fromkeys(m.METHODS, fail) for _ in range(6)]
    rows[0]["league"] = rows[1]["estimate"] = rows[4]["league"] = ok
    settings = [False] + [True] * 5
    summary = m.summary(rows, settings)
    assert summary["primary"] == dict(
        cases=6, passed=2, reference=1, difference=1, better=[0, 4], worse=[1], tied=[2, 3, 5]
    )
    assert summary["methods"]["league"]["comparisons"]["recovered"]["difference"] == 0
    assert summary["methods"]["league"]["outcomes"] == {"resolved": 2, "stopped": 4}
    with pytest.raises(ValueError):
        m.summary(rows[:5], settings)
