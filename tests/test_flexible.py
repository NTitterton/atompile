"""Check constrained rotation, dissipation, reversibility and restart data."""

from types import SimpleNamespace

import numpy as np

from nanollm.gears.flexible import COLUMNS, System, Thermal, angular, tangent, torque, viscous


def fixture(dt, stiffness=0.2):
    xyz = np.array(
        [[1.0, 0, 0], [2.0, 0, 0], [2.0, 1.0, 0], [7.0, 1.0, 0], [7.0, -1.0, 0], [7.0, 0.0, 0]]
    )
    frame = SimpleNamespace(
        xyz=xyz,
        pose=[0, 0, 6.0, 0],
        load=15,
        speed=[0.3, -0.2],
        split=3,
        fixed=np.array([True, False, False, True, True, False]),
        pair=SimpleNamespace(ratio=0.5),
        mass=np.full(len(xyz), 12.011),
        source=np.arange(len(xyz)),
    )

    def compute(x):
        q = x - xyz
        u = 0.5 * stiffness * float((q * q).sum())
        return u, -stiffness * q

    return frame, System(frame, compute, dt)


def test_exact_viscous_and_torque():
    x = np.array([[1.0, 2.0, 0.0], [2.0, -1.0, 4.0]])
    assert torque(x, tangent(x)) == 10
    assert np.isclose(angular(np.array([1.0, 4.0]), x, tangent(x) * -2), -2)
    for w in (0.4, -0.4, 0):
        for gamma in (0.0, 1e-8, 13.7, 600):
            v, work, dx = viscous(w, gamma, 0.03, 0.001)
            assert work >= 0 and abs(work + 0.015 * (v**2 - w**2)) < 1e-14
            assert np.isclose(v, w * np.exp(-gamma * 0.001 / 0.03))
            assert np.isclose(dx, 0.0005 * (v + w))


def test_follower_freely_damps_and_preserves_rotation():
    frame, system = fixture(0.0001, 0.0)
    state = system.initial(frame.xyz, np.zeros_like(frame.xyz), -0.5)
    for _ in range(100):
        system.advance(state)
    assert len(system.observation(state)) == len(COLUMNS)
    assert abs(system.observation(state)[9]) < 1e-12
    assert np.allclose(
        np.linalg.norm(state.x[system.b] - system.axis, axis=1), np.linalg.norm(system.b0, axis=1)
    )
    assert np.isclose(state.omega, -0.5 * np.exp(-system.drag / system.inertia * 0.01))
    assert state.net == 0 and state.load > 0 and state.theta < 0


def test_second_order_energy_and_constraints():
    def integrate(n):
        frame, system = fixture(0.01 / n)
        state = system.initial(frame.xyz, np.zeros_like(frame.xyz), -0.25)
        for _ in range(n):
            system.advance(state)
        assert np.isclose(state.x[0, 0], np.cos(0.003))
        assert state.positive >= state.net > 0 and state.load > 0
        assert np.all(state.v[frame.fixed] == 0)
        return abs(system.observation(state)[9])

    a = integrate(50)
    b = integrate(100)
    assert a > 0 and 3.8 < a / b < 4.2


def test_bath_keeps_anchors_and_uses_paired_noise():
    frame, system = fixture(0.0001)
    bath = Thermal(frame, system, 300, 10, 197)
    sample = bath.draw()
    frame.source[[1, 4]] = frame.source[[4, 1]]
    paired = Thermal(frame, system, 300, 10, 197)
    assert np.array_equal(sample[[1, 4]], paired.draw()[[4, 1]])
    s = system.initial(frame.xyz, sample * bath.scale)
    for _ in range(12):
        system.heat(s, bath.decay, bath.sigma, bath.draw())
    assert np.array_equal(s.x[frame.fixed], frame.xyz[frame.fixed])
    assert np.isfinite(system.heat_observation(s)).all()
    assert abs(s.net) > 0


def test_resumed_driven_and_heat_traces(tmp_path, monkeypatch):
    import pytest

    from nanollm.gears import segment_run

    frame, system = fixture(0.0001)
    engine = SimpleNamespace(compute=system.compute)
    monkeypatch.setattr(segment_run.segment, "observe", lambda *args: {"over_cutoff": 0})
    plan = segment_run.Plan("test", 0.1, 263, 300, 0.003, 0.003)
    for heat in (True, False):

        def trial(dest, limit=None, heat=heat):
            return segment_run.stage(
                dest,
                plan,
                frame,
                frame.xyz.copy(),
                np.zeros_like(frame.xyz),
                heat,
                engine,
                "fixture",
                block_ps=0.001,
                limit=limit,
            )

        control = tmp_path / ("heat" if heat else "loaded")
        folder = control / "repeat"
        ref = trial(control)
        assert trial(folder, 1) is None
        assert trial(folder, 1) is None
        other = trial(folder)
        assert np.array_equal(ref.x, other.x)
        assert np.array_equal(ref.v, other.v)
        assert np.array_equal(np.load(control / "history.npy"), np.load(folder / "history.npy"))
        assert trial(folder).step == 30
        (folder / "000020.npz").write_bytes(b"damaged")
        with pytest.raises(ValueError, match="checkpoint changed"):
            trial(folder)


def test_audit_reintegrates_torques_and_checks_each_checkpoint(tmp_path, monkeypatch):
    import pytest

    from nanollm.gears import flexible, segment_audit, segment_run

    frame, system = fixture(0.0001, stiffness=0)
    frame.bushing = frame.fixed.copy()
    engine = SimpleNamespace(compute=system.compute)
    monkeypatch.setattr(
        segment_run.segment,
        "observe",
        lambda *args: dict(over_cutoff=0, minimum_gap_angstrom=1.0, longest_bond_angstrom=1.1),
    )
    plan = segment_run.Plan("short", 0.1, 278, 300, 0.003, 0.003)
    for heat in [False, True]:
        folder = tmp_path / ("bath" if heat else "motion")
        args = (
            folder,
            plan,
            frame,
            frame.xyz.copy(),
            np.zeros_like(frame.xyz),
            heat,
            engine,
            "source",
        )
        state = segment_run.stage(*args, block_ps=0.001)
        caught = []
        final, values, record = segment_audit.replay(
            folder,
            plan,
            frame,
            engine,
            args[3],
            args[4],
            heat,
            "source",
            on_frame=lambda state, v, meta, sha, sink=caught: sink.append(v),
        )
        assert np.array_equal(state.x, final.x)
        assert record["steps"] == 30 and record["complete"] and record["saved_frames"] == 4
        assert len(caught) == 4 and (np.any(caught[-1][frame.fixed]) != heat)
        assert values["time_ps"][-1] == pytest.approx(0.003)
        curve = np.load(folder / "history.npy")
        col = (
            flexible.HEAT_COLUMNS.index("bath_heat_ev")
            if heat
            else flexible.COLUMNS.index("output_support_torque_ev")
        )
        curve[3, col] += 1.0
        with pytest.raises(ValueError, match="Invalid"):
            segment_audit.check_curve(curve, system, heat)
        curve = np.load(folder / "history.npy")
        curve[3, 0] += 0.01
        np.save(folder / "history.npy", curve)
        with pytest.raises(ValueError, match="checkpoint chain"):
            segment_audit.replay(folder, plan, frame, engine, args[3], args[4], heat, "source")


def test_relative_twist_and_averaged_contact():
    from nanollm.gears.segment_audit import angle_around_axis, motion

    p = np.array([[2, 0, 0], [0, -1, 0], [3, 4, 1]], dtype=float)
    q = tangent(p)
    assert np.isclose(angle_around_axis(p, q, np.ones(3)), np.pi / 2)
    t = np.linspace(0, 0.3, 7)
    frame = SimpleNamespace(
        pair=SimpleNamespace(
            driver=SimpleNamespace(period=1), follower=SimpleNamespace(period=0.5), ratio=0.5
        )
    )
    data = dict(
        time_ps=t,
        input_rad=1 + t,
        output_rad=2 - 0.5 * t,
        output_rad_ps=np.full_like(t, -0.5),
        reaction_nn=np.array([0, 1, 0, 4, 0, 1, 0], dtype=float),
    )
    result = motion(data, frame, 700)
    assert result["max_relative_phase_teeth"] < 1e-14
    assert result["peak_net_contact_ps"] == 700.15
    assert result["peak_mean_0p1ps_contact_nn"] == 2.0


def test_handoff_checks_terminal_frame_and_keeps_original_forces():
    import pytest

    from nanollm.gears.segment_audit import handoff

    x = np.zeros((4, 3))
    v = np.ones_like(x)
    bath = SimpleNamespace(x=x, v=v, f=v.copy(), potential=-8.0)
    state = SimpleNamespace(f=bath.f + 1e-13, potential=-8.0)
    error, energy = handoff(state, bath, x.copy(), v.copy())
    assert 0 < error < 1e-12 and energy == 0
    assert np.array_equal(bath.f, state.f)
    assert not np.shares_memory(bath.f, state.f)
    with pytest.raises(ValueError, match="terminal bath state"):
        handoff(state, bath, x, v + 1e-13)
    with pytest.raises(ValueError, match="terminal bath state"):
        handoff(state, bath, x + 1e-13, v)
    state.f[2, 1] += 0.001
    with pytest.raises(ValueError, match="forces"):
        handoff(state, bath, x, v)
    state.f = bath.f.copy()
    state.potential += 0.001
    with pytest.raises(ValueError, match="potential"):
        handoff(state, bath, x, v)
