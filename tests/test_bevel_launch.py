"""Angular kinetics, readout, work and heat with the actual end constraints."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from nanollm.bevel import dynamics as d
from nanollm.bevel import launch, motor


def model(load=810, dt=0.0002):
    des = d.Design(d.Mount(1.75, 1.0, 0.0), 0, 1 / 16, 0)
    q = d.Run(36, load, False, 0.0025)
    return launch.System(des.positions(), des, q, motor.Motor(1.25, 10, 2, 1, 0.001), dt)


def zero(x):
    return 0.0, np.zeros_like(x)


def initial(q, spinning=True):
    return q.start(q.origin, np.zeros_like(q.origin), *zero(q.origin), spinning=spinning)


def test_both_rotations_follow_cad_axes_and_torques():
    q = model()
    s = initial(q)
    rng = np.random.default_rng(721)
    s.f = rng.normal(size=s.x.shape)
    for end in q.ends:
        theta = -0.184
        r = Rotation.from_rotvec(end.axis * theta)
        z = r.apply(q.origin[end.gear] - end.center)
        s.x[end.gear] = end.center + z
        s.v[end.gear] = np.cross(0.093 * end.axis, z)
        x, t = end.pose(theta)
        np.testing.assert_allclose(x, s.x[end.ids], atol=1e-12, rtol=0)
        np.testing.assert_allclose(t * 0.093, s.v[end.ids], atol=1e-12, rtol=0)
        np.testing.assert_allclose(end.observe(s.x, s.v), (theta, 0.093), atol=1e-12)
        expected = np.cross(x - end.center, s.f[end.ids]).sum(0) @ end.axis
        assert end.torque(s.x, s.f) == pytest.approx(expected, abs=1e-10)
        h = 1e-6

        def energy(a, end=end):
            return -(end.pose(a)[0] * s.f[end.ids]).sum()

        assert expected == pytest.approx(
            (energy(theta - h) - energy(theta + h)) / (2 * h), abs=5e-6
        )


@pytest.mark.parametrize("load", [810, -810])
def test_zero_force_trajectory_and_energy(load):
    q = model(load)
    s = initial(q)
    torque = s.command
    w = q.trial.omega
    assert q.stride == 5
    assert len(q.row(s)) == len(launch.COLUMNS)
    for n in range(1, 6):
        q.advance(s, zero)
        t = q.dt * n
        assert s.rate[0] == pytest.approx(w + t * torque / q.inertia[0], abs=1e-13)
        assert s.angle[0] == pytest.approx(t * (s.rate[0] + w) / 2, abs=1e-13)
        assert s.rate[1] == pytest.approx(w * np.exp(-t * q.drag / q.inertia[1]), abs=1e-13)
        assert s.load == pytest.approx(0.5 * q.inertia[1] * (w**2 - s.rate[1] ** 2), abs=1e-13)
        assert s.positive == s.net == pytest.approx(torque * s.angle[0], abs=1e-13)
        assert s.load > 0
        assert abs(q.row(s)[launch.COLUMNS.index("residual_ev")]) < 1e-12
        if n < q.stride:
            assert s.command == torque
        else:
            assert 0 < abs(s.command) < abs(torque)
        q.check(s, spinning=True)
    s.x[q.ends[1].ids[0], 0] += 1e-8
    with pytest.raises(ValueError, match="Shaft"):
        q.check(s, spinning=True)


def test_heat_and_transition_preserve_all_constraints():
    q = model()
    states = []
    for seed in [713, 713, 714]:
        bath = launch.Bath(q, seed, 1, 300, 10)
        s = initial(q, False)
        for _ in range(4):
            bath.advance(s, zero)
        q.check(s, spinning=False)
        assert s.bath > 0
        assert abs(s.bath - launch.kinetic(q.mass, s.v)) < 2e-11
        states.append(s)
    np.testing.assert_array_equal(states[0].v, states[1].v)
    assert not np.array_equal(states[0].v, states[2].v)
    start = q.start(s.x, s.v, s.potential, s.f, spinning=True)
    q.check(start, spinning=True)
    assert not start.bath
    for end in q.ends:
        delta = np.cross(q.trial.omega * end.axis, s.x[end.gear] - end.center)
        np.testing.assert_allclose(start.v[end.gear] - s.v[end.gear], delta, atol=1e-12)
    with pytest.raises(ValueError, match="Moving"):
        bath.advance(start, zero)


def test_oscillating_gear_sites_harmonic_energy():
    q = model()

    def trial(dt):
        model_dt = model(dt=dt)
        s = initial(model_dt)

        def gradient(x):
            delta = x - q.origin
            return 3 * (delta**2).sum(), -6 * delta

        errors = []
        for _ in range(launch.count(0.003, dt)):
            model_dt.advance(s, gradient)
            errors.append(abs(model_dt.row(s)[11]))
        return max(errors)

    assert trial(0.0001) < 0.3 * trial(0.0002)


def test_bad_launch_timing_and_initial_frame():
    with pytest.raises(ValueError, match="whole"):
        launch.count(0.5, 0.00015)
    q = model()
    x = q.origin.copy()
    x[q.fixed] += 0.1
    with pytest.raises(ValueError, match="stationary"):
        q.start(x, np.zeros_like(x), *zero(x), spinning=True)


def loader(monkeypatch):
    import importlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("bevel_launch")


def test_plan_uses_the_locked_settings(monkeypatch):
    runner = loader(monkeypatch)
    cfg = runner.settings()
    jobs = runner.schedule(cfg)
    assert sum(j.blocks * j.count for j in jobs) == 2_280_000
    assert [sum(j.heat == b for j in jobs) for b in [True, False]] == [6, 40]
    assert len({j.name for j in jobs}) == 46
    assert len({runner.parts(cfg, i["id"]) for i in cfg["programs"]}) == 5
    assert [j.name for j in jobs if j.program == 59 and j.load < 0] == [
        "p59-refined-reverse",
        "p59-coarse-reverse",
        "p59-warm-a-reverse",
        "p59-warm-b-reverse",
    ]
    assert runner.spec(cfg)["protocol"] == runner.PIN


def fixture(runner, monkeypatch, folder):
    cfg = runner.settings()
    cfg["duty"].update(duration_ps=0.002, checkpoint_ps=0.001)
    cfg["heating"].update(duration_ps=0.002)
    monkeypatch.setattr(runner, "host", lambda: {"platform": "unit"})

    def fake_solver(x, _mode, _relaxation):
        return (
            dict(
                solver=dict(iterations=1, residual_fnorm_ev_a=0.0, converged=True),
                repeat=dict(force_error_ev_a=0.0, energy_error_ev=0.0),
                final_ev=0.0,
            ),
            dict(start=x, relaxed=x, final_force=np.zeros_like(x)),
        )

    monkeypatch.setattr(runner.elastic, "solve", fake_solver)
    monkeypatch.setattr(
        runner,
        "integrate",
        lambda cfg, sys, j, s, k: (runner.step(sys, s, zero, cfg, j, k), [0.0, 0.0]),
    )
    runner.operate(cfg, folder, "relax", name="center")
    return cfg


def test_bitwise_restart_with_heat(tmp_path, monkeypatch):
    runner = loader(monkeypatch)
    for folder in [tmp_path / "blocks", tmp_path / "continuous"]:
        cfg = fixture(runner, monkeypatch, folder)
        for stage, name in [("heat", "center-warm-a-heat"), ("run", "p41-warm-a-forward")]:
            if folder.name == "blocks":
                runner.operate(cfg, folder, stage, name=name, limit=1)
                assert (folder / name / "001.json").exists()
                assert not (folder / name / "002.json").exists()
            runner.operate(cfg, folder, stage, name=name)
            runner.operate(cfg, folder, stage, name=name)
    for f in (tmp_path / "blocks").rglob("*.json"):
        other = tmp_path / "continuous" / f.relative_to(tmp_path / "blocks")
        assert f.read_bytes() == other.read_bytes()
        assert f.with_suffix(".npz").read_bytes() == other.with_suffix(".npz").read_bytes()
    final = tmp_path / "blocks" / "p41-warm-a-forward" / "002.npz"
    b = bytearray(final.read_bytes())
    b[len(b) // 2] ^= 1
    final.write_bytes(b)
    with pytest.raises(ValueError, match="Changed block"):
        runner.operate(cfg, tmp_path / "blocks", "run", name="p41-warm-a-forward")


def test_short_native_force_step(monkeypatch):
    from nanollm.gears import stationary
    from nanollm.lammps import Simulator

    if not stationary.SHARED.exists():
        pytest.skip("Requires the serial shared LAMMPS library")
    try:
        Simulator.local()
    except FileNotFoundError:
        pytest.skip("Requires local LAMMPS and CH.airebo")
    runner = loader(monkeypatch)
    cfg = runner.settings()
    cfg["duty"].update(duration_ps=0.0004, checkpoint_ps=0.0002)
    job = next(j for j in runner.schedule(cfg) if j.name == "p59-coarse-forward")
    system = model()
    e, f = runner.elastic.reload(Simulator.local(), system.origin, 20250722)
    s = system.start(system.origin, np.zeros_like(f), e, f, spinning=True)
    for block in (1, 2):
        trace, errors = runner.integrate(cfg, system, job, s, block)
        assert trace.shape == (1, len(launch.COLUMNS))
        assert max(errors) < 1e-6
        assert trace[-1, -5] < 1e-6
        assert s.load > 0
    assert s.step == 2
