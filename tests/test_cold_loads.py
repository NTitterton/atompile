"""Require the known gains and losses before testing additional brakes."""

import json

import pytest

from atompile import cold_loads as g
from atompile.fetch import digest


def test_order_and_sources():
    jobs = g.groups()
    assert len(jobs) == len(set(jobs)) == 256
    assert all(k[-1] != 2 for k in jobs)
    assert set((w, i) for p, j, w, i in jobs) == {(w, i) for w in g.NAMES for i in g.loads.NEW}
    for k in jobs:
        g.loads.keycheck(k)
    cfg = json.loads(g.RULES.read_bytes())
    assert digest(g.RULES) == g.PIN
    assert (
        g.settings(
            dict(
                loads_pN_nm=cfg["loads_pN_nm"],
                panels=dict(zip(g.loads.PANELS, [0.005, 0.00125], strict=True)),
                span_A=81.5,
                axial_A=-5.75,
                supply_cap_eV=80,
            )
        )
        == cfg
    )


def panel(known, extra, delta):
    def record(ok, t):
        return dict(
            ok=ok,
            passed=ok,
            blocked=False,
            status="completed",
            rejected=[] if ok else ["support"],
            mean_torque_pN_nm=t + 880,
            work_eV=5.0,
            supply_eV=8.0,
            power_nW=4.0,
            uniform_eV=3.0 + delta,
        )

    return [
        {
            p: {k: record(k in (known if i == 2 else extra), i) for k in g.loads.CODE}
            for p in g.loads.PANELS
        }
        for i in g.loads.STEPS
    ]


def examples():
    keys = list(g.loads.CODE)
    choices = [k for k in keys if k not in g.GAINS and k != g.LOSS]
    old = set(choices[:118] + [g.LOSS])
    new = set(choices[:118]) | set(g.GAINS)
    keep = set(choices[:71])
    ctrl = {
        g.PRIOR: panel(old, keep, 0),
        g.UNIFORM: panel(set(choices[:111]), set(choices[:81]), 0),
    }
    test = {
        g.COLD: panel(new, keep | set(g.GAINS), 0.2),
        g.EQUAL: panel(set(choices[:118]), set(choices[:75]), -0.1),
    }
    return ctrl, test


def test_separate_robustness_and_work():
    ctrl, test = examples()
    result = g.grade(ctrl, test)
    assert result["primary"] == g.COLD and result["change"] == 2 and result["improved"]
    assert result["scores"][g.COLD]["robust"] == 73
    assert result["versus_previous"][g.COLD]["both"]["both"]
    equal = result["versus_previous"][g.EQUAL]["both"]
    assert equal["coverage"] and not equal["delivery"] and not equal["both"]
    uniform = result["versus_uniform"][g.COLD]["both"]
    assert not uniform["coverage"] and uniform["delivery"]
    assert all(result["transfer"][0]["across"][g.COLD])
    assert not any(result["transfer"][1]["across"][g.PRIOR])
    one = test[g.COLD][4]["5fs"][g.GAINS[0]]
    one.update(ok=False, passed=False, rejected=["clearance"])
    answer = g.grade(ctrl, test)
    assert answer["change"] == 1 and answer["transfer"][0]["across"][g.COLD] == [True] * 4 + [False]
    assert answer["versus_previous"][g.COLD]["both"]["step_changes"] == {"5fs": 1, "1.25fs": 2}


def test_nominal_is_frozen():
    ctrl, test = examples()
    test[g.COLD][2]["1.25fs"][g.GAINS[1]].update(ok=False, passed=False, rejected=["settled"])
    with pytest.raises(ValueError):
        g.grade(ctrl, test)
    with pytest.raises(ValueError):
        g.grade(ctrl, {g.COLD: test[g.COLD]})
    with pytest.raises(ValueError):
        g.step(test[g.COLD], "20fs")


def test_missing_groups_and_wrong_nominal(monkeypatch):
    drawings = {w: dict(name=w, moment_Da_A2=1, mass_mDa=g.loads.MASS) for w in g.NAMES}

    def block(row, moment, spec):
        _, j, _, _ = row["key"]
        return {k: dict(ok=True) for k in g.loads.CODE if k[0] == j}

    monkeypatch.setattr(g.loads, "decode", block)
    nom = [dict(key=[*k, 2]) for k in g.loads.old.cases(g.NAMES)]
    data = [dict(key=list(k)) for k in g.groups()]
    panels = g.join(drawings, {}, nom, data)
    assert all(len(g.loads.robust(k)) == 128 for k in panels.values())
    for bad in [data[:-1], data + [data[0]], data[::-1], [nom[0]] + data[1:]]:
        with pytest.raises(ValueError):
            g.join(drawings, {}, nom, bad)


def test_reports_when_available():
    if not g.OUT.exists():
        pytest.skip("Waiting for both five-load trials")
    info = json.loads(g.OUT.read_bytes())
    assert digest(g.RAW) == info["archive"] and info["rules"] == g.PIN
    assert info["recorded"] == info["repeated"] == 2048 and info["reused"] == 512
    for wheel in (g.PRIOR, g.UNIFORM, *g.NAMES):
        result = info["scores"][wheel]
        flags = [int(x, 16) for x in result["load_masks"]]
        assert [a.bit_count() for a in flags] == result["counts"]
        intersection = flags[0]
        for x in flags:
            intersection &= x
        assert intersection == int(result["masked"], 16)
        assert intersection.bit_count() == result["robust"]
