"""Check opposed track orientation, free seats and the fixed build for both commands."""

import importlib
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_stacked_rotors import assembly

from nanollm.gears import turnover
from nanollm.gears.parts import LIBRARY


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("bidirectional")


def test_proper_rotation_and_clearance():
    gear = assembly()
    gear.follower.atoms.xyz[:, 2] = [0.6, 0.8]
    model = turnover.Tracks("opposed", 3.5, 0.5, 0.25)
    mesh = model.assemble(gear)
    assert np.linalg.det(np.diag(turnover.HALF_TURN)) == 1
    assert model.gap(gear) == pytest.approx(100 - 2 * (3.5 + 1 + 0.8))
    for a, b in [(gear.driver, mesh.driver), (gear.follower, mesh.follower)]:
        assert b.inertia == pytest.approx(2 * a.inertia)
        np.testing.assert_array_equal(b.bonds, [[0, 1], [2, 3]])
        new = np.linalg.norm(np.diff(b.atoms.xyz[b.bonds], axis=1), axis=2)
        assert np.allclose(new, np.linalg.norm(a.atoms.xyz[0] - a.atoms.xyz[1]))
    assert mesh.follower.atoms.xyz[2, 2] == pytest.approx(100 - 7 - 0.6)
    gear.driver.atoms.xyz[0, 2] = 49
    with pytest.raises(ValueError, match="clearance"):
        model.assemble(gear)
    for field, bad in (
        ("orientation", "mirrored"),
        ("height", 20),
        ("stagger", np.inf),
        ("parking", np.nan),
    ):
        with pytest.raises(ValueError):
            replace(model, **{field: bad})


@pytest.mark.skipif(not LIBRARY.is_file(), reason="Build contact library first")
@pytest.mark.parametrize("face", turnover.LAYOUTS)
@pytest.mark.parametrize("p", [0, -0.23, 0.25])
def test_isolated_contact_sum_and_conjugacy(face, p):
    ref = assembly()
    ref.follower.atoms.xyz[1] = [3.12, -0.23, 0.85]
    model = turnover.Tracks(face, 0.5, 0.46, p)
    whole = model.assemble(ref)
    pose = whole.poses(0.13, 0.02, 9.6, 0.7)
    full = whole.contacts(pose, scale=1.01)
    np.testing.assert_allclose(full, model.independent(ref, pose, scale=1.01), atol=1e-10)
    if face == "opposed":
        other = whole.poses(-0.13 - 0.46 - 2 * p, -0.02, 9.6, 0.3)
        np.testing.assert_allclose(
            full * turnover.CONJUGATE, whole.contacts(other, scale=1.01), atol=1e-10
        )
        center = whole.contacts(whole.poses(-0.23 - p, 0.0, 9.6, 0.5))
        assert np.allclose(center[2:6], 0, atol=1e-12)
        assert abs(center[1]) > 1e-5
    with pytest.raises(ValueError):
        model.independent(ref, (*pose[:3], 1.51))


def test_matched_starts_and_no_test_leakage(study):
    cfg = study.settings()
    order = list(study.jobs(cfg, "development"))
    assert len(order) == len({study.fingerprint(j.contract()) for j in order}) == 2916
    for a, b in zip(order[::2], order[1::2], strict=True):
        assert a.policy == b.policy and a.task[:2] == b.task[:2]
        assert a.task[2] == replace(b.task[2], setup=0)
        assert a.task[2].request().loads == (1620,)
        assert b.task[2].request().loads == (-1620,)

    def key(t):
        return t.start, t.dx, t.dz, t.scale

    train, val, test, dur = [
        study.cases(cfg, k) for k in ("development", "validation", "test", "duration")
    ]
    assert [len(domain) for domain in (train, val, test, dur)] == [9, 17, 32, 8]
    assert set(dur.values()) == set(list(test.values())[:8])
    assert Counter(t.start for t in test.values()) == {1: 8, 3: 8, 5: 8, 7: 8}
    used = {
        key(t)
        for t in [*train.values(), *val.values(), *study.park.frames(study.park.settings(), "test")]
    }
    for old in (study.base.setup(), dict(study.fb.settings(), base="B", wheel="S32")):
        for stage in ("validation", "test"):
            used.update(key(t) for t in study.base.frames(old, stage).values())
    assert not used.intersection(map(key, test.values()))
    with pytest.raises(ValueError):
        list(study.jobs(cfg, "test"))
    with pytest.raises(ValueError):
        study.decide(cfg, "selection", dict(plan=dict(stage="test")))


def test_subsets_flip_only_the_orientation(study):
    cfg = study.settings()
    proto = study.digest(study.PLAN)
    top = {face: [list(x) for x in study.menu(cfg) if x[0] == face][:3] for face in study.ARMS}
    prior = dict(protocol=proto, phase="shortlist", choices=top)
    assert len(list(study.jobs(cfg, "validation", prior))) == 204
    chosen = {"parallel": [top["parallel"][0]], "opposed": [top["opposed"][1]]}
    best = dict(protocol=proto, phase="selection", winner=chosen["parallel"][0], choices=chosen)
    test = list(study.jobs(cfg, "test", best))
    assert len(test) == 640
    assert len(list(study.jobs(cfg, "duration", best))) == 96
    policies = {j.policy for j in test}
    assert tuple(cfg["reference"]) in policies
    for row in chosen.values():
        for face in study.ARMS:
            assert (face, *row[0][1:]) in policies
    assert study.objective(0.8, 0.8) == pytest.approx(0.8)
    assert study.objective(0.8, 0) == study.objective(0, 0.8) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        study.layouts(cfg, "test", dict(best, winner=cfg["reference"]))


def test_real_trimmed_pair(study):
    if not (study.fb.SNAPSHOT.exists() and LIBRARY.is_file()):
        pytest.skip("Needs the v1 snapshot and native contacts")
    cfg = study.settings()
    bench = study.base.drive.fw.Bench(study.fb.SNAPSHOT, cfg["snapshot"])
    mesh = bench.meshes[15]
    for s in cfg["grid"]["stagger_teeth"]:
        for z in cfg["grid"]["axial_angstrom"]:
            tracks = turnover.Tracks("opposed", z, s, -s / 2)
            p = tracks.assemble(mesh)
            assert tracks.gap(mesh) > 10.71
            poses = p.poses([0, 0.08, -0.08], [0, 0.03, -0.03], 121.55, [z, z + 0.8, z - 0.8])
            result = p.contacts(poses)
            assert np.allclose(result[0, 2:6], 0, atol=1e-11)
            np.testing.assert_allclose(result[1] * turnover.CONJUGATE, result[2], atol=1e-9)
            for row, pose in zip(result, poses, strict=True):
                np.testing.assert_allclose(row, tracks.independent(mesh, pose), atol=1e-9)
    for job in study.jobs(cfg, "development"):
        if job.policy != tuple(cfg["reference"]) or job.task[2].setup:
            continue
        t = job.task[2]
        expected = bench.machine(replace(t, design=replace(t.design, stagger=job.policy[3])))
        actual = study.machine(bench, job)
        for want, got in zip(expected[:2], actual[:2], strict=True):
            for a, b in [(want.driver, got.driver), (want.follower, got.follower)]:
                assert a.inertia == b.inertia
                np.testing.assert_array_equal(a.atoms.xyz, b.atoms.xyz)
                np.testing.assert_array_equal(a.bonds, b.bonds)
        assert expected[2:] == actual[2:]


def test_weaker_sign_determines_success(study):
    score = importlib.import_module("two_way_results")
    cfg = study.settings()
    cases = list(study.cases(cfg, "test").values())

    def point(i, x, y):
        def entry(v):
            return dict(
                run=dict(admissible=v is not None, delivery_fraction=v),
                trial=study.asdict(cases[i]),
                index=i,
            )

        return score.pair(entry(x), entry(y))

    baseline = [point(i, 0.96, 0.6) for i in range(32)]
    improved = [point(i, 0.82, 0.8) for i in range(32)]
    c = score.contrast(cfg, improved, baseline, interval=True)
    assert c["difference"] == pytest.approx(0.2)
    assert c["interval"] == pytest.approx([0.2, 0.2])
    assert c["common"] == 32 and c["on_common"] == pytest.approx(0.2)
    for i in range(0, 32, 4):
        improved[i] = point(i, 0.96, None)
        assert improved[i]["floor"] == 0
        assert improved[i]["training"] == pytest.approx(0.12)
    changed = score.contrast(cfg, improved, baseline, interval=True)
    assert changed["lost"] == list(range(0, 32, 4)) and changed["common"] == 24
    assert changed["difference"] == pytest.approx(0)
    assert changed["interval"] == pytest.approx([0, 0], abs=1e-10)
    assert changed["on_common"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="installations"):
        score.contrast(cfg, improved, baseline[::-1])


def test_selection_uses_only_the_registered_decisions(study):
    cfg = study.settings()
    menu = list(study.menu(cfg))
    face = {k: [list(p) for p in menu if p[0] == k][:3] for k in study.ARMS}
    prior = dict(choices=face, phase="shortlist", protocol=study.digest(study.PLAN))
    jobs = list(study.jobs(cfg, "validation", prior))
    rows = []
    for j in jobs:
        k = j.policy[0]
        g = face[k].index(list(j.policy))
        v = [0.99, 0.85, 0.82][g]
        if g == 0 and j.task[1] < 5 and j.task[2].setup == 7:
            v = 0
        if k == "parallel":
            v *= 0.95
        row = j.contract()
        row.update(
            run=dict(
                request={"loads": list(j.task[2].request().loads)},
                delivery_fraction=v,
                admissible=v > 0,
            )
        )
        rows.append(row)
    data = dict(plan=dict(stage="validation"), rows=rows)
    outcome = study.decide(cfg, "selection", data, prior)
    assert outcome["winner"] == face["opposed"][1]
    assert outcome["choices"] == {k: [face[k][1]] for k in study.ARMS}
    rows[1]["initial_contact_ev"] = -7.0
    with pytest.raises(ValueError, match="pair"):
        study.decide(cfg, "selection", data, prior)
    with pytest.raises(ValueError, match="pair"):
        list(study.paired(rows[:2]))
    with pytest.raises(ValueError):
        list(study.paired(rows[:1]))


def test_recover_completed_runs(study):
    score = importlib.import_module("two_way_results")
    p = Path("reports")
    if not (p / score.ARCHIVE).exists():
        pytest.skip("Full campaign has not been archived")
    result = score.build(study.RUNS, p, p, "duration", True, False)
    assert result["reference"]["n"] == 18
    assert result["stages"]["development"]["trials"] == 2916
    for sample in result["test"].values():
        assert sample["contrasts"]["overall_minus_reference"]["n"] == 32


def test_exact_start_with_and_without_multiply_add_contraction(study):
    from types import SimpleNamespace

    phase = 0.18981732177734384
    separate, fused = study.seated_angles(0, phase)
    assert (separate, fused) == (3.2770379679907116, 3.277037967990711)
    assert np.nextafter(separate, 0) == fused
    trace = np.zeros((1, 18))
    gear = SimpleNamespace(
        follower=SimpleNamespace(teeth=32), contacts=lambda pose, scale: np.zeros(8)
    )
    m = dict(
        clock=0,
        initial_phase_teeth=phase,
        span_angstrom=121.85,
        axial_angstrom=0,
        request=dict(scale=1),
    )
    for value in (separate, fused):
        trace[0, 2] = value
        assert study.initial(gear, m, trace)["initial_angle_rad"] == value
    for value in (np.nextafter(separate, np.inf), np.nextafter(fused, 0), np.nan):
        trace[0, 2] = value
        with pytest.raises(ValueError, match="angle"):
            study.initial(gear, m, trace)
    trace[0, 2] = fused
    for i in (0, 1, 3, 4, 14, 15):
        trace[0, i] = 1e-16
        with pytest.raises(ValueError, match="velocity"):
            study.initial(gear, m, trace)
        trace[0, i] = 0
