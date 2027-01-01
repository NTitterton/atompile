"""Counterfactual placements, strict joining and failure accounting from the public tables."""

import json
from itertools import product

import pytest
from test_torque_rise_run import source

from atompile import shaft_trials as m

a = m.drive
REF = a.MOUNTS.index(a.REFERENCE)
CHOSEN = dict.fromkeys(a.NAMES, REF)
MOMENT = 14000 / a.brake.DA_A2_TO_EV_PS2


def settings():
    src = source(1)
    del src["initial_phase_teeth"]
    return dict(
        src, version="constant-torque-v1", pitches=16, span_angstrom=81.5, axial_angstrom=-5.75
    )


def key(arm=REF):
    return (a.TARGET, arm, 0, "5fs", a.DIRECTIONS[0])


def test_conditions_exclude_results():
    cfg = settings()
    item = m.setting(0, key(), None, cfg, MOMENT)
    assert item["arm"] == "grid" and item["windows"] == 1
    assert item["profile"] == "every2" and item["placement"] == REF
    assert json.loads(item["settings_json"]) == cfg
    for name, v in (
        ("passed", False),
        ("initial_phase_teeth", 0.0),
        ("clock", 4),
        ("dt_ps", 5.0),
        ("torque_pn_nm", -535.0),
        ("driver_inertia_ev_ps2", float("nan")),
        ("span_angstrom", 81.25),
    ):
        with pytest.raises(ValueError):
            m.setting(0, key(), None, dict(cfg, **{name: v}), MOMENT)
    for arm, (shift, command) in a.PROFILES.items():
        item = m.setting(0, key(arm), CHOSEN, dict(cfg, span_angstrom=81.5 + shift), MOMENT)
        assert item["placement"] == REF and item["profile"] == command and item["windows"] == 3


def test_retain_absences():
    release = dict(error="Unresolved initial load", angle=None, field=None)
    start = m.setting(0, key("chosen"), CHOSEN, settings(), MOMENT)
    t, h, slots, grade = m.separate(start, release, None, MOMENT)
    assert not grade["ok"] and t["faults"] == ["unseated"] and t["failed_window"] == 1
    assert t["credit_eV"] == 0.0 and t["torque_pN_nm"] is None and not h["gain"]
    assert len(slots) == 3 and all(not s["measured"] and s["passed"] is None for s in slots)
    assert m.recover(t, h) == (release, None)
    assert m.assembly({}, start, release) is None
    for change in (dict(id=1), dict(gain=[1.0])):
        with pytest.raises(ValueError):
            m.recover(t, dict(h, **change))
    for change in (dict(error="bad"), dict(field=[0.0] * 8), dict(other=True)):
        with pytest.raises(ValueError):
            m.seat(dict(release, **change))


def test_both_steps_count_once():
    pool = {}
    for n, arm, j, h, way in product(a.NAMES, a.PROFILES, range(16), a.STEPS, a.DIRECTIONS):
        pool[n, arm, j, h, way] = (len(pool), dict(ok=True, work_eV=37 if h == "5fs" else 36))
    pool[a.BASE, "chosen", 1, "5fs", a.DIRECTIONS[0]][1].update(ok=False, work_eV=0)
    rows = list(m.pairs(pool))
    assert len(rows) == 512 and sum(r["primary"] for r in rows) == 64
    assert sum(r["robust"] for r in rows) == 384
    assert sorted(r[k] for r in rows for k in ("coarse_id", "fine_id")) == list(range(1024))
    assert [r["credit_eV"] for r in rows if r["disagreed"]] == [0.0]
    assert {r["credit_eV"] for r in rows if r["passed"]} == {36}


def test_records_are_aligned(monkeypatch):
    h = dict(
        starts=[dict(id=0)],
        trials=[dict(id=0)],
        signals=[dict(id=0)],
        intervals=[dict(id=0, window=i) for i in (1, 2, 3)],
    )
    monkeypatch.setattr(m, "rows", lambda db, k, split: iter(h[k]))
    assert len(list(m.records(None, "confirmation"))) == 1
    h["intervals"].reverse()
    with pytest.raises(ValueError):
        list(m.records(None, "confirmation"))
    h["signals"][0]["id"] = 1
    with pytest.raises(ValueError):
        list(m.records(None, "confirmation"))


def test_signed_setup_and_geometry():
    sample = dict(
        gear="toy",
        atomic_numbers=[6, 1],
        positions_angstrom=[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        bond_index=[[0, 1]],
    )
    spec = dict(atoms=2, signature=m.geometry.signature(sample))
    sample["sha256"] = spec["signature"]
    one = m.body(sample, spec)
    start = m.setting(0, key(), None, settings(), MOMENT)
    launch = m.assembly({"S8": one, a.TARGET: one}, start, dict(angle=0.1))
    assert launch.z.tolist() == [6, 1, 6, 1] and launch.bonds.tolist() == [[0, 1], [2, 3]]
    assert launch.initial[:, 2].tolist() == [0.0, 0.0, -5.75, -5.75]
    sample["atomic_numbers"].reverse()
    with pytest.raises(ValueError):
        m.body(sample, spec)
