"""Indexing changes only one rotor, while preserving cold starts and the common clock."""

import importlib
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_stacked_rotors import assembly

from nanollm.gears import indexing
from nanollm.gears.parts import LIBRARY, rotate


@pytest.fixture
def game(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("tooth_game")


def test_indexed_follower():
    mesh = assembly()
    ref = indexing.IndexedTracks(0)
    source = ref.assemble(mesh)
    assert np.array_equal(source.follower.atoms.xyz, ref.base().assemble(mesh).follower.atoms.xyz)
    for k in (1, 4, 16, 31):
        dest = indexing.IndexedTracks(k).assemble(mesh)
        assert np.array_equal(source.driver.atoms.xyz, dest.driver.atoms.xyz)
        assert np.array_equal(source.follower.atoms.xyz[:2], dest.follower.atoms.xyz[:2])
        wanted = rotate(source.follower.atoms.xyz[2:], k * math.tau / 32)
        np.testing.assert_allclose(wanted, dest.follower.atoms.xyz[2:], atol=1e-12)
        assert np.array_equal(source.follower.bonds, dest.follower.bonds)
        assert dest.follower.inertia == pytest.approx(2 * mesh.follower.inertia)
    for k in (-1, 3.4, 32, True):
        with pytest.raises(ValueError):
            indexing.IndexedTracks(k)
    with pytest.raises(ValueError):
        indexing.IndexedTracks(16).assemble(replace(mesh, follower=replace(mesh.follower, teeth=8)))


@pytest.mark.skipif(not LIBRARY.is_file(), reason="Needs contact kernel")
def test_sum_every_force_component_and_direction():
    mesh = assembly()
    for k in (0, 3, 11, 30):
        tracks = indexing.IndexedTracks(k, height=0.5)
        whole = tracks.assemble(mesh)
        poses = mesh.poses(np.arange(24) / 8, 0.03, 9.0, 0.45)
        for scale in (0.99, 1.01):
            values = tracks.independent(mesh, poses, scale=scale)
            assert np.any(values[:, 5])
            np.testing.assert_allclose(
                values, whole.contacts(poses, scale=scale), atol=1e-9, rtol=1e-9
            )
            np.testing.assert_allclose(tracks.independent(mesh, poses[0], scale=scale), values[0])
        with pytest.raises(ValueError):
            tracks.independent(mesh, [1.0, 1.0, 9.0, 2.0])


def test_static_control(game):
    screen = game.static
    doc = game.base.read(screen.OUTPUT)
    assert screen.check(doc) == 4
    assert doc["output_rim"][0]["above_tenth"] == 0
    assert doc["output_rim"][1]["median_angstrom"] > 0
    doc["ranking"].reverse()
    with pytest.raises(ValueError, match="selection"):
        screen.check(doc)
    examples = [dict(index=i, restoring_pn_nm=[-1, 10]) for i in range(32)]
    examples[4]["restoring_pn_nm"] = [1, 1]
    examples[6]["restoring_pn_nm"] = [3, 1]
    examples[7]["restoring_pn_nm"] = [1, 3]
    assert screen.ranking(examples)[:4] == [6, 7, 4, 0]
    with pytest.raises(ValueError, match="torque"):
        screen.ranking(examples[:-1])


def decision(game, phase):
    if phase == "development":
        return None
    return dict(
        protocol=game.static.PIN,
        phase="shortlist" if phase == "validation" else "selection",
        choices=[2, 3, 4] if phase == "validation" else [2],
    )


def test_starting_teeth_and_test_pairing(game):
    cfg = game.static.settings()
    sets = {}
    for stage, n in [("development", 576), ("validation", 102), ("test", 384), ("duration", 64)]:
        order = list(game.jobs(cfg, stage, decision(game, stage)))
        assert len(order) == n
        assert len({game.fingerprint(j.contract()) for j in order}) == n
        for a, b in zip(order[::2], order[1::2], strict=True):
            x, y = a.task[2], b.task[2]
            assert a.policy == b.policy and x == replace(y, setup=0)
            assert x.request().loads == (1620,) and y.request().loads == (-1620,)
            assert x.request().start == y.request().start == 0
        mounts = game.cases(cfg, stage)
        sets[stage] = {(t.start, t.dx, t.dz, t.scale) for t in mounts.values()}
        assert len(sets[stage]) == len(mounts)
        if stage == "test":
            assert Counter(t.start for t in mounts.values()) == {j: 4 for j in range(8)}
        if stage == "validation":
            assert Counter(mounts[i].start for i in range(1, 17)) == {j: 2 for j in range(8)}
    assert sets["test"].isdisjoint(sets["development"] | sets["validation"])
    assert sets["duration"] < sets["test"]
    assert game.indices(cfg, "test", dict(decision(game, "test"), choices=[4])) == [0, 4]
    with pytest.raises(ValueError, match="choices"):
        game.indices(cfg, "validation", dict(decision(game, "validation"), choices=[0, 3, 6]))
    with pytest.raises(ValueError, match="driver tooth"):
        replace(order[0].task[2], start=8).request()


def test_an_even_tooth_is_really_rotated(game):
    cfg = game.static.settings()
    root = next(
        (
            d
            for d in [Path("artifacts/tables/atompile"), game.fb.SNAPSHOT]
            if (d / "manifest.json").exists()
        ),
        None,
    )
    if root is None:
        pytest.skip("Optional rotor data")
    bench = game.base.drive.fw.Bench(root, cfg["snapshot"])
    selected = decision(game, "validation")
    jobs = game.jobs(cfg, "validation", selected)
    even = next(j for j in jobs if j.task[2].start == 2)
    active, whole, _, mount, q = game.rig.machine(bench, even)
    orig = bench.meshes[cfg["program"]]
    assert mount.clock == 30 and q.start == 0
    assert len(whole.driver.atoms) + len(whole.follower.atoms) == 198230
    expected = rotate(even.tracks().assemble(orig).driver.atoms.xyz, 2 * orig.driver.period)
    np.testing.assert_allclose(active.driver.atoms.xyz, expected, atol=1e-12)


def test_trace_extension_and_peak(game):
    tr = np.zeros((5, 18))
    tr[:, 2] = np.array([-2, -1, 0, 1, 2]) * math.tau / 32
    tr[:, 13] = [0, -0.36, 0.1, -0.05, 0.35]
    m = dict(dt_ps=2400.0)
    actual = game.trace_summary(tr, m)
    assert actual["follower_pitch"] == 31 and actual["at_peak"] == 1
    assert actual["prefix_steps"] == 2
    tr[2, -1] = 0.5
    assert game.trace_summary(tr[:3], m)["prefix_sha256"] == actual["prefix_sha256"]
    for row, column in [(2, 1), (0, -1), (1, 0)]:
        changed = tr.copy()
        changed[row, column] += 1
        assert game.trace_summary(changed, m)["prefix_sha256"] != actual["prefix_sha256"]


def test_self_play_never_selects_reference_or_tests(game):
    cfg = game.static.settings()
    rows = []
    for j in game.jobs(cfg, "development"):
        load = j.task[2].request().loads[0]
        k = j.policy[0]
        run = dict(request=dict(loads=[load]), admissible=True, delivery_fraction=(32 - k) / 32)
        rows.append(dict(policy=[k], index=j.task[1], run=run))
    record = dict(plan=dict(stage="development"), rows=rows)
    short = game.decide(cfg, "shortlist", record)
    assert short["choices"][0] == 1 and 0 not in short["choices"]
    assert len(set(short["choices"])) == 3
    with pytest.raises(ValueError):
        game.decide(cfg, "shortlist", dict(record, plan=dict(stage="test")))
    with pytest.raises(ValueError, match="Incomplete"):
        game.decide(cfg, "shortlist", dict(record, rows=rows[:-2]))


def test_reuse_the_first_window(game):
    analysis = importlib.import_module("tooth_results")
    cfg = game.static.settings()

    def stub(stage):
        for job in game.jobs(cfg, stage, decision(game, stage)):
            yield dict(
                **job.contract(),
                run=dict(
                    request=dict(loads=list(job.task[-1].request().loads)),
                    status="completed",
                    steps=123,
                ),
                trace=dict(prefix_steps=123, prefix_sha256="a" * 64),
            )

    short = list(stub("test"))
    extended = list(stub("duration"))
    assert analysis.continuations(short, extended) == dict(
        comparisons=64, seated=64, identical_steps=64 * 123
    )
    extended[0]["trace"]["prefix_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="cycle"):
        analysis.continuations(short, extended)
    extended[0]["trial"]["dx"] += 0.01
    with pytest.raises(ValueError, match="extension"):
        analysis.continuations(short, extended)


def test_score_and_explain_a_known_pair(game):
    import gzip
    import json

    analysis = importlib.import_module("tooth_results")
    archive = json.loads(gzip.decompress(Path("reports/starting-speed-runs.json.gz").read_bytes()))
    examples = {
        r["starts"][0]["run"]["request"]["loads"][0]: r["starts"][0]["run"]
        for r in archive["rows"]
        if r["index"] == 1 and r["seating"] == "free" and r["trial"]["dt"] == 0.01
    }
    good, bad = examples[1620], examples[-1620]
    assert good["admissible"] and "phase" in bad["failures"]
    cfg = game.static.settings()
    choice = decision(game, "test")
    roles = analysis.roles(cfg, choice)
    rows = []
    for job in game.jobs(cfg, "test", choice):
        load = job.task[2].request().loads[0]
        m = bad if job.policy == (0,) and load < 0 else good
        rows.append(
            dict(
                **job.contract(),
                run=dict(m, request=dict(loads=[load])),
                trace=dict(follower_pitch=11.2),
            )
        )
    panel = analysis.panel(cfg, "test", rows, roles)
    for d in panel.values():
        assert d["results"]["overall"]["both"] == 32
        assert d["results"]["reference"]["both"] == 0
        assert d["sectors"]["reference"]["negative"]["in_sector"] == 32
        assert d["sectors"]["overall"]["negative"]["in_sector"] == 0
        assert d["contrasts"]["overall_minus_reference"]["interval"] == pytest.approx(
            [good["delivery_fraction"]] * 2
        )
        assert d["contrasts"]["static_minus_overall"]["interval"] == [0, 0]
    assert len(list(analysis.flat("test", rows, roles))) == 384
    with pytest.raises(ValueError, match="order"):
        analysis.panel(cfg, "test", rows[2:], roles)


def test_published_tooth_archive(game):
    a = importlib.import_module("tooth_results")
    if not (Path("reports") / a.ARCHIVE).exists():
        pytest.skip("Awaiting complete study")
    result = a.build(game.RUNS, Path("reports"), Path("reports"), "duration", True, False)
    assert result["trials"] in (998, 1126)
    assert result["continuation"]["comparisons"] == 64
    assert result["reference"]["changed_grades"] == 0


def test_nearest_sector_wraps_and_resolves_ties_backward(game):
    module = importlib.import_module("phase_sector")
    values = np.array([31.98, 0.02, 0.1])
    assert module.position(values, 0.005, 0.5) == dict(
        sample=0, pitch=31.98, sector=31, stable=False
    )
    assert module.position(values, 0.005, 0.505)["sector"] == 0
    assert module.position(values, 0.005, 2.0)["stable"]
    for invalid in (-1.0, 0.133, 2.01):
        with pytest.raises(ValueError):
            module.position(values, 0.005, invalid)


def test_count_exposure_even_if_crossing_between_samples(game):
    module = importlib.import_module("phase_sector")

    class Trial:
        def __len__(self):
            return 4800

    trial = Trial()
    t = trial.state = {
        "time_ps": np.arange(4801),
        "follower_rad": np.zeros(4801),
        "phase_teeth": np.zeros(4801),
    }
    t["follower_rad"][1:4] = 11.05 * (math.tau / 32)
    events = trial.interval = {
        k: np.zeros(4800)
        for k in (
            "min_phase_teeth",
            "max_phase_teeth",
            "peak_phase_tick",
            "first_over_tick",
            "over_count",
        )
    }
    events["min_phase_teeth"][1] = -0.315
    events["peak_phase_tick"][1] = 120
    events["over_count"][1] = 25
    events["first_over_tick"][1] = 100
    trial.info = dict(
        id="A",
        index=0,
        load_pn_nm=-1620,
        dt_ps=0.005,
        seating="free",
        speed="at-rest",
        admissible=False,
        failures="phase",
        first_ps=1.5,
        peak_ps=1.6,
        peak_phase_teeth=0.315,
    )
    rec = module.observation(trial)
    assert rec["first"]["sample"] == 1
    assert rec["peak"]["sample"] == 2
    summary = module.group([rec])
    assert summary["failed_intervals"][11] == 3
    assert summary["first"]["in_sector"] == 1
    assert summary["peak"]["in_sector"] == 1
    trial.info["first_ps"] = 2
    with pytest.raises(ValueError):
        module.observation(trial)
