import math
from copy import deepcopy

import pytest
from test_light_drive import moves
from test_shaft_trials import MOMENT, settings

from atompile import light_replay as a

m, d = a.m, a.d
DRIVER = 8000 / d.brake.DA_A2_TO_EV_PS2
n = "gear-0"
mount = m.rule.MOUNT
desc = dict(name=n, moment_Da_A2=MOMENT)


def launch(v, i=0):
    _, _, j, step, sign = v
    dt = 0.005 if step == "5fs" else 0.00125
    direction = 1 if sign == d.DIRECTIONS[0] else -1
    src = settings()
    src.update(
        span_angstrom=80.5,
        clock=(5 - j) % 16,
        dt_ps=dt,
        requested_steps=round(672 / dt),
        torque_pn_nm=direction * 535,
        target_driver_rad_ps=direction * math.tau / 336,
    )
    src["request"]["loads"] = [direction * 1070]
    return a.setting(i, v, mount, src, MOMENT, DRIVER)


def blank(offset=0):
    rows = []
    for key in m.rule.layout(n):
        for sign in d.DIRECTIONS:
            s = launch((*key, sign), offset + len(rows))
            release = dict(angle=None, field=None, error="Unresolved initial load")
            trial, obs, slots, g = m.shaft.separate(s, release, None, MOMENT)
            assert not g["ok"]
            rows.append((s, trial, obs, slots))
    return rows


def test_inputs():
    key = (n, "chosen", 0, "5fs", d.DIRECTIONS[0])
    src = dict(settings(), span_angstrom=80.5)
    s = a.setting(2, key, mount, src, MOMENT, DRIVER)
    assert s["drawing"] == n and s["motor_pN_nm"] == 535 and s["brake_pN_nm"] == 1070
    for row in (
        dict(src, span_angstrom=81.5),
        dict(src, outcome=True),
        dict(src, driver_inertia_ev_ps2=1234),
    ):
        with pytest.raises(ValueError):
            a.setting(2, key, mount, row, MOMENT, DRIVER)
    for j in (8, 10, True, -1, 100):
        with pytest.raises(ValueError):
            a.setting(2, key, j, src, MOMENT, DRIVER)
    with pytest.raises(ValueError):
        a.setting(2, (d.REGULAR, *key[1:]), mount, src, MOMENT, DRIVER)


def test_reconstruct_without_a_completed_start():
    trial = blank(64)
    results, measured, payload = a.check(trial, desc, mount, DRIVER, 64)
    assert len(results) == 64 and measured == 0 and m.joined.valid(payload)
    assert list(a.paired("cuts", n, results))[0] == dict(
        panel="cuts",
        drawing=n,
        position=0,
        direction=d.DIRECTIONS[0],
        coarse_id=64,
        fine_id=66,
        passed=False,
        disagreed=False,
        first_passed=False,
        work_eV=0,
        uniform_eV=0,
        mean_torque_pN_nm=0,
        input_upper_eV=None,
    )
    for broken in (trial[:-1], trial + [trial[-1]], trial[::-1]):
        with pytest.raises(ValueError):
            a.check(broken, desc, mount, DRIVER, 64)
    with pytest.raises(ValueError):
        a.check(trial, desc, mount, DRIVER, 0)
    for i, bad in ((0, {"position": 3}), (1, {"credit_eV": 5}), (2, {"gain": [2.0]})):
        corrupt = deepcopy(trial)
        corrupt[30][i].update(bad)
        with pytest.raises(ValueError):
            a.check(corrupt, desc, mount, DRIVER, 64)
    trial[-1][3].pop()
    with pytest.raises(ValueError):
        a.check(trial, desc, mount, DRIVER, 64)


def test_paired_when_a_grid_disagrees():
    data = {key: (i, row) for i, (key, row) in enumerate(moves().items())}
    first = next(iter(data))
    rows = list(a.paired("bridges", n, data))
    assert len(rows) == 32 and all(row["mean_torque_pN_nm"] == 300 for row in rows)
    data[first][1].update(ok=False)
    miss = next(a.paired("bridges", n, data))
    assert miss["disagreed"] and miss["first_passed"] and not miss["passed"]
    assert miss["work_eV"] == miss["uniform_eV"] == miss["mean_torque_pN_nm"] == 0
    assert miss["input_upper_eV"] is None
