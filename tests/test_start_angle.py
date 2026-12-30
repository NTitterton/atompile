"""Tests of preparation, pairing and service accounting without an integrator."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from atompile import start_angle as p
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN
from nanollm.workshop import start_angle as solve


def config():
    b = Path("configs/start-angle.json").read_bytes()
    assert hashlib.sha256(b).hexdigest() == p.PIN
    return json.loads(b)


def fake():
    rule = config()
    settings = dict(rule["settings"], loads_pN_nm=[650, 787.5, 1070, 1062.5, 1200])
    fleet = {
        k: dict(mass_mDa=m, follower=k, driver="S8", envelope_A=[3, 4, 5], diameters_A=[3, 4])
        for k, m in rule["mass_mDa"].items()
    }
    return rule, settings, fleet


def test_fixture():
    r, s, d = fake()
    p.validate(r, s, d)
    assert p.ATTEMPTS == 4 * 5 * 16 * 2 * 2
    for name, v in (
        ("max_offset_pitch", 0.31),
        ("path_samples", 128),
        ("attempts_per_pass", 1281),
        ("positions", 8),
        ("passes", 1),
        ("controls", ["ring-90", "free-92"]),
        ("starts", []),
    ):
        with pytest.raises(ValueError):
            p.validate({**r, name: v}, s, d)
    d[p.TRANSFER]["mass_mDa"] -= 1
    with pytest.raises(ValueError):
        p.validate(r, s, d)


def field():
    q = np.zeros((257, 8))
    q[:, 7] = 0.68
    return q


def angles():
    return dict(zip(p.LEVELS, [0.01, -0.18, 0.14, -0.12, 0.10], strict=True))


def fake_scan():
    a = angles()
    return dict(
        equilibria=list(a.values()),
        missing={},
        paths={p.target(a, m, d).hex(): field().tolist() for m, d in product(p.METHODS, p.COLD)},
    )


def test_direction_and_midpoint():
    a = angles()
    for m, expected in (
        ("unloaded", [0.01, 0.01]),
        ("middle", [-0.02, -0.02]),
        ("full", [0.14, -0.18]),
        ("quarter", [0.1, -0.12]),
        ("opposite", [-0.18, 0.14]),
    ):
        both = [p.target(a, m, s) for s in p.COLD]
        assert both == pytest.approx(expected)
        assert (both[0] == both[1]) == (m in p.COMMON)
    a[-1070] = None
    assert p.target(a, "middle", p.COLD[0]) is None
    assert p.target(a, "full", p.COLD[0]) == 0.14
    assert p.target(a, "full", p.COLD[1]) is None
    for wrong in ([0.0] * 3, ["not_a_number"] * 3):
        with pytest.raises(ValueError):
            p.target({**a, 0: wrong}, "quarter", p.COLD[1])
    with pytest.raises(ValueError):
        p.target(a, "middle", "moving_forward")


def test_unresolved_is_a_miss():
    prep = p.preparation(0.1, None, None)
    assert p.adjusted(prep, None)["ok"] is False
    with pytest.raises(ValueError):
        p.preparation(None, None, field())
    with pytest.raises(ValueError):
        p.adjusted(prep, {})
    with pytest.raises(ValueError):
        p.adjusted(p.preparation(0.1, 0.1, field()), None)


def test_charge_each_climb_even_when_the_arc_ends_lower():
    q = field()
    q[1:4, 0] = [0.3, -0.1, 0.2]
    q[4:, 0] = -0.15
    prep = p.preparation(0.01, -0.3, q)
    assert prep["extra_eV"] == pytest.approx(0.60)
    assert prep["delta_eV"] == -0.15
    assert prep["rejected"] == []
    q[70, 1] = 9 / EV_PER_ANGSTROM_TO_NN
    q[42, 7] = 0.679
    assert p.preparation(0.01, -0.301, q)["rejected"] == [
        "setup_support",
        "setup_clearance",
        "setup_phase",
    ]
    with pytest.raises(ValueError):
        p.preparation(0.1, 0.1, q)
    for other in (q[:-1], np.full(q.shape, np.nan), q[:, 1:]):
        with pytest.raises(ValueError):
            p.preparation(0.01, 0.02, other)


def launch(ok=True):
    return dict(
        ok=ok,
        passed=ok,
        blocked=False,
        supply_eV=79.75,
        mean_torque_pN_nm=910.0,
        power_nW=10.0,
        uniform_eV=33.0,
        variable_eV=2.0,
        rejected=[] if ok else ["support"],
        status="completed",
    )


def test_cap_and_setup_flags():
    prep = p.preparation(0.1, 0.08, field())
    assert p.adjusted({**prep, "extra_eV": 0.25}, launch())["ok"]
    bigger = p.adjusted({**prep, "extra_eV": 0.251}, launch())
    assert bigger["blocked"] and not bigger["ok"] and bigger["rejected"] == ["supply"]
    failed = {**prep, "rejected": ["setup_phase"]}
    assert not p.adjusted(failed, launch())["ok"]
    assert p.adjusted(failed, launch(False))["rejected"] == ["support", "setup_phase"]
    assert p.adjusted(prep, launch(False)) == launch(False)
    assert launch()["supply_eV"] == 79.75


def test_indexed_sweeps():
    c = fake_scan()
    report = solve.inspect(c)
    assert len(report) == 10 and len(c["paths"]) == 6
    a, b = (report["middle", s] for s in p.COLD)
    assert a == b
    d = deepcopy(c)
    d["paths"][(0.14).hex()][0][0] = 0.2
    with pytest.raises(ValueError):
        solve.inspect(d)
    d = deepcopy(c)
    d["paths"]["third"] = field().tolist()
    with pytest.raises(ValueError):
        solve.inspect(d)
    d = deepcopy(c)
    d["missing"]["1070"] = "unresolved"
    with pytest.raises(ValueError):
        solve.inspect(d)


def complete():
    data = {
        step: {k: launch() for k in product(range(16), p.motion.DRIVES, p.motion.STARTS)}
        for step in p.motion.PANELS
    }
    recipes = {
        method: {
            step: {k: deepcopy(records[k]) for k in p.indices()} for step, records in data.items()
        }
        for method in p.METHODS
    }
    return data, recipes


def test_keep_other_96_starts_and_require_both_steps_and_signs():
    prior, recipes = complete()
    first, second = p.motion.PANELS
    fwd, rev = p.COLD
    for j in range(16):
        k = (j, "torque", rev)
        prior[first][k] = launch(False)
        recipes["unloaded"][first][k] = launch(False)
    recipes["middle"][second][0, "torque", fwd] = launch(False)
    result = p.grade(prior, recipes)
    middle = result["methods"]["middle"]
    assert middle["cold"]["passing_both"] == 31 and middle["two_way"] == list(range(1, 16))
    assert middle["passing"] == 127 and not middle["qualifies"]
    assert result["versus_unloaded"]["middle"]["lost"] == [[0, "torque", fwd]]
    assert len(result["versus_unloaded"]["middle"]["gained"]) == 16
    assert result["methods"]["full"]["qualifies"]
    assert not result["methods"]["full"]["common_angle_qualifies"]
    prior[second][1, "speed", fwd] = launch(False)
    assert not p.grade(prior, recipes)["methods"]["full"]["qualifies"]


def test_panel_identity():
    prior, recipes = complete()
    assert p.grade(prior, recipes)["methods"]["middle"]["common_angle_qualifies"]
    k = next(p.indices())
    first = p.motion.PANELS[0]
    recipes["unloaded"][first][k]["power_nW"] = 99.0
    with pytest.raises(ValueError, match="control"):
        p.grade(prior, recipes)
    del recipes["quarter"][first][k]
    with pytest.raises(ValueError, match="Missing"):
        p.grade(prior, recipes)
