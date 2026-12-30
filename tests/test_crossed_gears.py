"""Crossed Gears requires a gain on both new bodies at equal mass."""

import json
from itertools import product
from pathlib import Path

import pytest

from atompile import crossed_gears as a


def read(name):
    return json.loads(Path("configs", name + ".json").read_bytes())


def test_cross_assignment():
    rule, base, service = map(read, ("crossed-gears", "five-loads", "service-motion"))
    check = a.settings(rule, base, service)
    assert check["loads_pN_nm"][2] == 1070
    assert base["loads_pN_nm"][2] == 925
    for k, v in (
        ("teeth", {}),
        ("body", {}),
        ("load_pN_nm", 925),
        ("drawings", 5),
        ("mass_caps_Da", [116000, 125000, 129000]),
        ("settings", {}),
        ("steps_fs", [5, 2.5]),
        ("masks", [451, 451, 451, 451]),
    ):
        with pytest.raises(ValueError):
            a.settings({**rule, k: v}, base, service)


def panel():
    starts = list(product(range(16), a.motion.DRIVES, a.motion.STARTS))
    return {
        k: {
            p: {
                case: dict(
                    passed=True,
                    ok=True,
                    blocked=False,
                    status="completed",
                    rejected=[],
                    mean_torque_pN_nm=900.0,
                    supply_eV=50.0,
                    power_nW=10.0,
                    uniform_eV=32.0,
                    variable_eV=6.0,
                )
                for case in starts
            }
            for p in a.motion.PANELS
        }
        for k in a.NAMES
    }


def test_crossover_is_not_a_pooled_total():
    d = panel()
    before = a.summary(d)
    assert before["primary"] == {"free-92": 0, "ring-94": 0}
    assert not before["transfers"]
    x = (15, "torque", "cold_forward")
    y = (0, "speed", "moving_reverse")
    for name in ("free-92-uniform", "search-296-uniform"):
        d[name]["1.25fs"][x].update(ok=False, blocked=True)
        d[name]["5fs"][y].update(ok=False, blocked=True)
    d["ring-94-indexed"]["5fs"][x].update(ok=False, blocked=True)
    mixed = a.summary(d)
    assert mixed["primary"] == {"free-92": 2, "ring-94": -1}
    assert not mixed["transfers"]
    assert mixed["changes"]["ring-94"]["torque"]["lost"] == [list(x)]
    assert mixed["changes"]["free-92"]["speed"]["gained"] == [list(y)]
    assert mixed["changes"]["free-92"]["both"]["matched"] == 126
    d["ring-94-uniform"]["1.25fs"][x].update(ok=False, blocked=True)
    d["ring-94-uniform"]["5fs"][y].update(ok=False, blocked=True)
    yes = a.summary(d)
    assert yes["transfers"] and yes["primary"]["ring-94"] == 1
    assert len(yes["interiors"]) == 6
    del d["search-296-indexed"]["5fs"][x]
    with pytest.raises(ValueError):
        a.summary(d)
