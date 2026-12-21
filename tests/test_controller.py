"""Exercise the live motor without opening any saved actions or outcome grades."""

import copy
import importlib
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from atompile.release import Package
from nanollm.transmission import controller as ctrl
from nanollm.transmission import governor_geometry as gg


@pytest.fixture(scope="module")
def pack():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path("scripts").resolve()))
        yield importlib.import_module("governor_package")


@pytest.fixture(scope="module")
def initial(pack):
    r = pack.replay
    rows = []
    for i, (key, job, entry) in enumerate(r.paths(r.inputs(r.REPORTS))):
        labels = r.measurements.flatten(pack.events.label(job, entry), entry)
        row = pack.info(i, dict(id=key, **labels), entry["run"])
        rows.append({k: row[k] for k in ctrl.INITIAL})
    return rows


def test_initial_data_exclude_long_outcomes(initial):
    assert len(initial) == len({q["id"] for q in initial}) == 144
    assert set(ctrl.INITIAL).isdisjoint(
        {"action_sha256", "passed", "delivery", "steps", "peak_phase_teeth", "throughput"}
    )
    for q in initial:
        params, cfg, n = ctrl.settings(q)
        assert params.shape == (23,)
        assert cfg["requested_steps"] == n * 4800
        assert n in (100, 200)
        assert (params[12] == 0) == (q["speed"] == "at-rest")
        assert params[18] == q["target_driver_rad_ps"] and params[19] == -params[18] / 4
    for k, v in [
        ("target_driver_rad_ps", 0.2),
        ("support_nn", 6),
        ("index", True),
        ("initial_phase_teeth", 0.5),
        ("clock", 4),
        ("load_pn_nm", 0),
    ]:
        with pytest.raises(ValueError):
            ctrl.settings(dict(initial[0], **{k: v}))


def test_site_order_bonds_and_inertia():
    n = np.array([6, 1, 1, 1, 1], np.int8)
    xyz = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], np.float64)
    ij = np.column_stack((np.zeros(4, int), np.arange(1, 5)))
    s = gg.Shaft(n, xyz, ij, 5)
    assert s.inertia == pytest.approx(gg.INERTIA_CONVERSION * 4 * 1.008)
    sites, bonds = s.tables(0)
    q = gg.decode(0, sites, bonds)
    assert np.array_equal(q.packed(), s.packed())
    assert np.array_equal(q.bonds, ij)
    with pytest.raises(ValueError):
        gg.Shaft(n, xyz, ij, 4)
    with pytest.raises(ValueError):
        gg.Shaft(n, xyz, ij[::-1, ::-1], 5)
    with pytest.raises(ValueError):
        gg.Shaft(n, xyz, np.vstack([ij, ij[0]]), 5)
    with pytest.raises(ValueError):
        gg.decode(1, sites, bonds)


@pytest.fixture(scope="module")
def bench(pack, initial, tmp_path_factory):
    if not shutil.which("cc"):
        pytest.skip("Requires a C11 compiler")
    snapshot = next(
        (
            f
            for f in (Path("artifacts/tables/atompile"), Path("artifacts/snapshots/v1/atompile"))
            if (f / "manifest.json").exists()
        ),
        None,
    )
    if snapshot is None:
        pytest.skip("Requires the AtomPile rotor tables")
    temp = tmp_path_factory.mktemp("initial")
    root = temp / "launch"
    pkg = Package(root, link_large=False)
    source = pack.material.parts(snapshot, pack.replay.REPORTS)
    tally = pack.material.store(pkg, temp, source)
    assert tally == dict(sites=414596, bonds=694156)
    file = temp / "initial.parquet"
    pq.write_table(pa.Table.from_pylist(initial), file)
    pkg.table("episodes", "train", file)
    pkg.finish(pack.CARD, "Initial conditions", "episodes", dict(PARENT="demo", TRACES="demo"))
    sha = digest(root / "manifest.json")
    b = ctrl.Bench(root, sha256=sha)
    assert b.requests() == initial
    assert pack.material.match(b._assembly, source, exact=True) == 0
    return b


def test_step_and_score_boundary(bench):
    record = bench.requests(
        index=0, speed="at-rest", seating="free", dt_ps=0.005, load_pn_nm=-1620
    )[0]
    key = record["id"]
    with bench.launch(key) as sim:
        assert sim.steps == 0 and sim.reference() == 1.5
        assert not sim.done and sim.result is None
        obs = sim.observation
        for value in (-1, True, 0j, float("nan"), [1], 1.51, np.inf, np.bool_(False)):
            with pytest.raises(ValueError):
                sim.step(value)
        assert sim.steps == 0 and sim.observation == obs
        with pytest.raises(TypeError):
            copy.copy(sim)
        result = sim.step(1.5)
        assert result["time_ps"] == 1 and sim.steps == 200 and len(sim.actions) == 1
        assert sim.trace().shape == (201, 18)
        assert (sim.trace()[:-1, -1] == 1.5).all()
        assert sim.trace()[-1, -1] == 0
        sim.trace()[:] = 0
        assert sim.observation == result
    with pytest.raises(RuntimeError):
        sim.step(0)
    sim.close()
    with bench.launch(key) as second:
        assert second.observation == obs
        assert second.step(0) != result


def test_command_windows_against_original(bench):
    if not ctrl.gv.LIBRARY.exists():
        pytest.skip("Build the uninterrupted simulator for the exact comparison")
    audit = importlib.import_module("check_controller")
    for load in (1620, -1620):
        for dt in (0.005, 0.01):
            row = bench.requests(load_pn_nm=load, dt_ps=dt)[-1]
            result = audit.compare(bench, row, repeats=1)
            assert result["steps"] == int(8 / dt)


def test_real_gymnasium_decisions(bench):
    gym = pytest.importorskip("gymnasium")
    from nanollm.control_env import GovernorEnv

    with GovernorEnv(bench, max_actions=2, speed="at-rest") as env:
        start, info = env.reset(seed=67)
        assert np.array_equal(start, [0.0, 0.0])
        with pytest.raises(ValueError):
            env.step(0.0)
        a, reward, done, trunc, detail = env.step([1.5])
        assert env.observation_space.contains(a) and reward == 0 and not done and not trunc
        assert detail["time_ps"] == 1 and "result" not in detail
        _, reward, done, trunc, detail = env.step([0])
        assert trunc and not done and reward == 0 and "result" not in detail
        with pytest.raises(gym.error.ResetNeeded):
            env.step([1.0])
        assert env.reset(seed=67)[1] == info
        with pytest.raises(ValueError):
            env.reset(options={"id": "bad"})
        assert np.array_equal(env.step([1.5])[0], a)
    with pytest.raises(ValueError):
        GovernorEnv(bench, index=11)
