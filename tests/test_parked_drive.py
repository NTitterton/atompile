"""A parking angle changes the initial contact, never the requested reverse duty."""

import importlib
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.gears.parts import Mesh, Rotor
from nanollm.geometry import Atoms


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("parked_drive")


def test_installed_tooth_persistence_and_freshness(study):
    cfg = study.settings()

    def key(t):
        return t.start, t.dx, t.dz, t.scale

    previous = set()
    for older in (study.base.setup(), dict(study.fb.settings(), base="B", wheel="S32")):
        for phase in ("development", "validation", "test"):
            previous.update(key(t) for t in study.base.frames(older, phase).values())
    train = study.frames(cfg, "calibration")
    test = study.frames(cfg, "test")
    assert len(train) == 9 and len(test) == 32
    assert set(map(key, train)) & previous == set(map(key, train[:2]))
    assert not set(map(key, test)) & (previous | set(map(key, train)))
    assert Counter(t.start for t in test) == {1: 8, 3: 8, 5: 8, 7: 8}
    assert all(t.condition == "reverse" for t in train + test)
    assert all(
        abs(t.dx) <= 0.25 and abs(t.dz) <= 0.9 and 0.99 <= t.scale <= 1.01 for t in train + test
    )
    for phase, n in (("test", 192), ("jitter", 96), ("duration", 36)):
        jobs = list(study.schedule(cfg, phase, -0.375))
        assert len(jobs) == n
        assert len(list(study.schedule(cfg, phase, 0.25))) == 2 * n // 3
        assert len(list(study.schedule(cfg, phase, 0))) == 2 * n // 3
        errors = defaultdict(set)
        unique = set()
        for j in jobs:
            (k, z, g), i, t = j.task
            assert (k, z, g) == (100, 0.3, 1.4) and key(t) == key(test[i])
            assert t.pitches == (96 if phase == "duration" else 32)
            q = t.request()
            assert q.loads == (-1620,) and q.pitch_ps == 150
            errors[i].add(j.error)
            assert abs(j.error) <= 0.025
            assert (j.error != 0) == (phase == "jitter")
            unique.add(study.fingerprint(j.contract()))
        assert all(len(x) == 1 for x in errors.values())
        assert len(unique) == n
        if phase == "duration":
            assert set(errors) == {0, 1, 2, 3}
    for phase, bad in (("calibration", 0), ("test", None), ("duration", 0.111)):
        with pytest.raises(ValueError):
            list(study.schedule(cfg, phase, bad))


def test_angles_include_the_flywheel(study):
    def rotor(k, teeth, r):
        sites = Atoms(np.array([6, 1]), np.array([[r, 0.0, 0.0], [0.0, -r, 0.0]]))
        return Rotor(k, teeth, sites, np.array([[0, 1]]), k)

    base = Mesh(rotor("driver", 8, 12.0), rotor("output", 32, 48.0))
    active, whole, gap = study.base.drive.fw.add_wheel(base, rotor("disk", 32, 48.0), 0)
    inner = SimpleNamespace(machine=lambda t: (active, whole, gap, None, None))
    control = study.Fixture(inner, 0).machine(None)
    assert control[0] is active and control[1] is whole
    for p in (0.25, -0.125, 0.525):
        a, w, *_ = study.Fixture(inner, p).machine(None)
        assert a.driver.inertia == pytest.approx(whole.driver.inertia)
        assert a.driver.extra == active.driver.extra
        assert np.array_equal(a.driver.atoms.xyz, w.driver.atoms.xyz[:2])
        for part, initial, sign in ((w.driver, whole.driver, 1), (w.follower, whole.follower, -1)):
            u = part.atoms.xyz
            v = initial.atoms.xyz
            delta = np.angle((u[:, 0] + 1j * u[:, 1]) / (v[:, 0] + 1j * v[:, 1]))
            assert np.allclose(delta, sign * p * 2 * np.pi / part.teeth, atol=1e-14)
            assert np.array_equal(u[:, 2], v[:, 2])
            assert np.array_equal(part.bonds, initial.bonds)
    for z in (float("nan"), float("inf"), 0.526):
        with pytest.raises(ValueError):
            study.Fixture(inner, z)


def test_calibration_worst_three_and_ties(monkeypatch, study):
    cfg = study.settings()
    monkeypatch.setattr(study, "check", lambda j, r: None)

    def fake(angle, idx):
        if angle == 0.5 and idx <= 5:
            return 1.0
        if abs(angle) in (0.125, 0.25):
            return 0.6
        return 0.1

    rows = [
        dict(run=dict(admissible=True, delivery_fraction=fake(j.offset, j.task[1])))
        for j in study.schedule(cfg, "calibration")
    ]
    selection = study.choose(cfg, rows)
    assert selection["angle"] == -0.125
    easy = selection["scores"][-1]
    assert easy["mean"] > 0.6 and easy["robust"] == pytest.approx(0.4)
    with pytest.raises(ValueError):
        study.choose(cfg, rows[:-1])


def test_surcharge_cannot_create_an_improvement(study):
    analysis = importlib.import_module("parking_results")
    control = dict(
        index=8,
        trial={"start": 3},
        parking_error=-0.014,
        offset=0,
        initial_contact_ev=-0.4,
        run=dict(admissible=True, delta_energy_ev=-1.0, positive_work_ev=8.0, load_work_ev=7.0),
    )
    target = dict(control, offset=0.125, initial_contact_ev=0.1)
    assert analysis.surcharge(target, control) == (0.5, 7 / 9.5)
    assert analysis.surcharge(dict(target, initial_contact_ev=-0.9), control) == (0.0, 7 / 9.0)
    assert analysis.surcharge(dict(target, run=dict(admissible=False)), control) == (0.5, 0.0)
    assert analysis.surcharge(
        target, {k: v for k, v in control.items() if k != "initial_contact_ev"}
    ) == (None, None)
    for bad in (
        target,
        dict(control, index=0),
        dict(control, parking_error=0.0),
        dict(control, trial={}),
    ):
        with pytest.raises(ValueError):
            analysis.surcharge(target, bad)


def test_resampling_reuses_whole_pairs_inside_tooth(study):
    analysis = importlib.import_module("parking_results")
    cfg = study.settings()
    t = cfg["starts"] * 8
    y = np.arange(len(t), dtype=float) / 64
    x = y + np.repeat(0.1, len(y)) + np.asarray(t) * 0.02
    assert analysis.interval(cfg, x, y, t) == pytest.approx([0.18, 0.18])
    vals = analysis.interval(cfg, y, np.zeros_like(y), t)
    assert 0 < vals[0] < y.mean() < vals[1] < 0.5
    with pytest.raises(ValueError):
        analysis.interval(cfg, x, y, t[:-1] + [1])


def test_rescore_parked(study):
    data = importlib.import_module("parking_results").verify(Path("reports"))
    assert data["through"] == "duration" and data["selection"]["angle"] == 0.25
    assert data["trials"] == 297 and data["steps"] == 365280000
    test = data["test"]["0.005"]
    assert test["quarter"] == test["selected"]
    assert test["quarter"]["passed_ids"] == [12, 13, 17, 24, 25, 29]
    assert test["original"]["passed_ids"] == [16, 24]
    assert 0 < test["quarter"]["minus_original"]["interval"][0] < 0.026
    assert data["test"]["0.0025"]["quarter"]["passed"] == 7
    for choices in data["duration"].values():
        assert all(v["passed"] == 0 for v in choices.values())


def test_extended_requests_reuse_first_four_starts(study):
    duration = importlib.import_module("parking_duration")
    jobs, cfg, meta, old, keep = duration.design(Path("reports"))
    assert len(jobs) == 128 and len(keep) == 16
    assert cfg["test"]["dt_ps"] == [0.005, 0.0025] and cfg["test"]["pitches"] == 96
    assert meta["parent"] == study.digest(Path("reports/parked-drive.json"))
    for j, r in zip(jobs, old["test"]["rows"], strict=True):
        key = study.fingerprint(j.contract())
        assert (key in keep) == (r["index"] < 4)
        if key in keep:
            duration.check_pair(j, r, keep[key])
            with pytest.raises(ValueError, match="initial"):
                duration.check_pair(j, dict(r, first_pitch_progress=9.9), keep[key])


def test_interval_replay_on_first_four(study):
    end = importlib.import_module("parking_endurance")
    _, _, _, old, known = end.study.design(Path("reports"))
    rows = list(known.values())
    first = [r for r in old["test"]["rows"] if r["index"] < 4]
    table = list(end.flat(rows, first))
    assert len(table) == 16 and all(
        t["reused"] and not t["previous_pass"] and t["host"] == "Mac" for t in table
    )
    for k in range(4):
        group = rows[8 * (k // 2) + k % 2 : 8 * (k // 2 + 1) : 2]
        assert len(group) == 4
        readings = end.load_limits(group)
        assert readings["completed"] == 4
        assert sum(map(len, readings["first_overload_by_turn"])) == 2
        assert max(readings["peak_nn"]) > 8
    with pytest.raises(ValueError):
        end.load_limits(rows)
    change = end.transition(dict(passed_ids=[1, 2], score=0.25), dict(passed_ids=[2, 3], score=0.3))
    assert (change["gained"], change["retained"], change["lost"]) == ([3], [2], [1])
    assert change["change"] == pytest.approx(0.05)


def test_recover_three_turn_gains_from_flat_table(study):
    import csv
    import statistics

    end = importlib.import_module("parking_endurance")
    folder = Path("reports")
    cert = end.verify(folder)
    with (folder / end.TABLE).open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 128 and sum(r["reused"] == "True" for r in rows) == 16
    assert sum(int(r["steps"]) for r in rows) == cert["steps"]
    for dt, designs in cert["results"].items():
        for rec in designs.values():
            group = [
                r
                for r in rows
                if float(r["dt_ps"]) == float(dt) and float(r["offset"]) == rec["offset"]
            ]
            assert sorted(int(r["index"]) for r in group) == list(range(32))
            assert all(int(r["pitches"]) == 96 for r in group)
            passed = {int(r["index"]) for r in group if r["admissible"] == "True"}
            prior = {int(r["index"]) for r in group if r["previous_pass"] == "True"}
            assert passed == set(rec["passed_ids"])
            assert sorted(passed & prior) == rec["change_from_first"]["retained"]
            assert sorted(prior - passed) == rec["change_from_first"]["lost"]
            assert sorted(passed - prior) == rec["change_from_first"]["gained"]
            values = [
                float(r["delivery_fraction"]) if r["admissible"] == "True" else 0.0 for r in group
            ]
            assert statistics.fmean(values) == pytest.approx(rec["score"], abs=1e-12)
            assert [float(r["delivery_with_failures"]) for r in group] == pytest.approx(values)
            seen = set()
            for j, indices in enumerate(rec["supports"]["first_overload_by_turn"], start=1):
                overloaded = {
                    int(r["index"])
                    for r in group
                    if r[f"peak_reaction_nn_{j}"]
                    and float(r[f"peak_reaction_nn_{j}"]) > float(r["support_nn"])
                }
                assert indices == sorted(overloaded - seen)
                seen.update(overloaded)
            assert not passed & seen
