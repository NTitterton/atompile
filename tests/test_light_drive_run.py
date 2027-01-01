from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.workshop import light_drive as run

r = run.rule
b = run.build


def test_old_slots_and_small_boxes():
    cfg = r.settings()
    rows, _ = r.four(cfg)
    old = r.source(cfg, "four-cuts")
    name = sorted(old["results"].keys() & rows.keys())[0]
    draw = rows[name]
    record = dict(
        panel="cuts",
        protocol=r.PIN,
        selected=name,
        drawing=draw,
        order=[r.static(name, draw["carbon_sha256"], old["results"][name])],
    )
    assert old["drawings"][name]["removed"] == record["drawing"]["removed"]
    assert record["order"][0]["passed"] is False
    assert r.drive.location(name, "chosen", {name: r.MOUNT}) == (80.5, -5.75, "every2", 3)
    assert len(r.layout(name)) == 32


def test_output_once_without_clobber(tmp_path, monkeypatch):
    dest = tmp_path / "choice.json"
    monkeypatch.setattr(run.f, "budget", lambda *_: None)
    pin = run.write(dest, dict(choice="a"), True, 1)
    assert run.write(dest, dict(choice="a"), False, 1) == pin
    with pytest.raises(ValueError):
        run.write(dest, dict(choice="b"), False, 1)
    with pytest.raises(ValueError):
        run.write(dest, dict(choice="a"), True, 1)
    with pytest.raises(ValueError):
        run.output("../report")


def fake(env, key, selection, reverse=False):
    assert selection == {key[0]: 9}
    return dict(
        key=list(key),
        release=[key[2]],
        rows={d: dict(steps=2, reverse=False) for d in r.drive.DIRECTIONS[:: -1 if reverse else 1]},
    )


def audit(env, record, key, selection):
    assert list(key) == record["key"]
    return {(*key, d): record["rows"][d] for d in r.drive.DIRECTIONS}


def test_both_directions_and_resume(monkeypatch, tmp_path):
    env = SimpleNamespace(stamp={"stamp": 299})
    monkeypatch.setattr(run.f, "budget", lambda *_: None)
    monkeypatch.setattr(run, "sample", fake)
    monkeypatch.setattr(run, "audit", audit)
    opts = dict(panel="evolved", root=tmp_path, reserve_gb=1, workers=2)
    first = SimpleNamespace(**opts, phase=run.PHASES[0])
    repeat = SimpleNamespace(**opts, phase=run.PHASES[1])
    name = "demo"
    select = {name: r.MOUNT}
    run.run(first, env, select, name)
    run.run(first, env, select, name)
    run.run(repeat, env, select, name)
    data = run.collect(repeat, env, name)
    with pytest.raises(ValueError):
        run.run(first, env, select, name)
    grades, cohort = b.measurements(env, name, data, audit, run.encode)
    assert len(grades) == 64 and len(cohort) == 32
    data[1]["release"] = [12]
    with pytest.raises(ValueError, match="Re-seated"):
        b.measurements(env, name, data, audit, run.encode)
    env.stamp["stamp"] += 1
    with pytest.raises(ValueError):
        run.collect(repeat, env, name)


def test_nominal_parent_pairs_include_both_grids():
    selection = {n: r.MOUNT for n in r.drive.NAMES}
    trials = r.drive.layout("confirm", selection)
    for name in (r.drive.BASE, r.drive.TARGET):
        assert tuple(k for k in trials if k[:2] == (name, r.ARM)) == r.layout(name)
    good = dict(
        ok=True,
        first=True,
        work_eV=2.0,
        uniform_eV=1.0,
        supply_eV=3.0,
        torque_pN_nm=2.0,
        rejected=[],
    )
    a = {(r.ARM, 0, d): dict.fromkeys(r.drive.STEPS, good) for d in r.drive.DIRECTIONS}
    bad = dict(good, ok=False, first_failure=2, rejected=["phase"])
    other = {k: v.copy() for k, v in a.items()}
    k = next(iter(other))
    other[k]["1.25fs"] = bad
    info = b.contrast(a, r.MASS, other, r.cut.MASS)
    assert info["mean_work_change_eV"] == 1 and info["mass_saved_mDa"] == 296328
    assert info["both"] == 1 and info["only_first"] == [list(k)] and info["passes_gained"] == 1
    assert info["mean_difference_on_common_passes"]["5fs"]["work_eV"] == 0.0


def test_panel_sources():
    for name in r.PANELS:
        assert run.output(name).name == f"light-drive-{name}.json"
        assert run.output(name, True).name == f"light-drive-{name}-choice.json"
