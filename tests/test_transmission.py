"""Independent direct forces, acceleration, reaction and work on the three-rotor train."""

import math

import numpy as np
import pytest

from nanollm.gears import parts
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from nanollm.transmission import dynamics as dyn


@pytest.fixture(scope="module")
def domain():
    if not all(p.exists() for p in (parts.REFERENCE, parts.LIBRARY, dyn.LIBRARY)):
        pytest.skip("Build the CAD reference and contact libraries first")
    return dyn.Domain()


def test_operating_bounds():
    for kw in (
        {"pitch": float("nan")},
        {"scale": 0.94},
        {"load": 0},
        {"dx1": 2},
        {"start": True},
        {"cold": 1},
        {"support": 0},
        {"dz2": float("inf")},
    ):
        with pytest.raises(ValueError):
            dyn.Duty(**kw)


def test_train_build(domain):
    m = dyn.build(domain)
    assert sum(len(r.atoms) for r in m.rotors) == 27130
    assert len(dyn.menus(domain)) == 9
    assert math.prod(map(len, dyn.menus(domain))) == 44**3 * (9 * 7 * 16) ** 2
    assert m.centers == ((0, 0, 0), (80.75, 0, 0), (180.7, 0, 0))
    assert m.centers[2][0] > m.rotors[0].radius + m.rotors[2].radius + 10.2
    for program in [
        dyn.CENTER[:-1],
        dyn.CENTER[:-1] + (16,),
        dyn.CENTER[:-1] + (False,),
        (99,) + dyn.CENTER[1:],
    ]:
        with pytest.raises(ValueError):
            dyn.build(domain, program)
    with pytest.raises(ValueError):
        dyn.integrate(m, 8, 0.04, (0.0, 0.0))


MANUAL = (28, 59, 28, 0, 6, 0, 8, 0, 7)


@pytest.mark.parametrize("cold,sign,start", [(False, 1, 0), (False, -1, 9), (True, -1, 5)])
def test_joint_seating_gradient_and_acceleration(domain, cold, sign, start):
    duty = dyn.Duty(
        start=start, load=sign * 900, cold=cold, dx1=0.03, dx2=-0.02, dz2=0.1, scale=1.001
    )
    m = dyn.build(domain, MANUAL, duty)
    x = np.array([0.048, -0.091])
    h = 2e-6
    values, jac, _ = m.objective(np.vstack((x, x + h * np.eye(2), x - h * np.eye(2))))
    np.testing.assert_allclose((values[1:3] - values[3:]) / (2 * h), jac[0], atol=1e-5, rtol=3e-7)
    phase = m.seat()
    angles = m.start_angles(phase)
    ab, bc = m.contact(angles)
    assert abs(ab[5] + bc[4]) < 5e-4
    assert abs(bc[5] - (0 if cold else duty.load / EV_TO_PN_NM)) < 3e-4
    pa, pb, pc = m.periods
    # Shifting one whole tooth per interface leaves both engagement phases unchanged.
    assert math.isclose(angles[0] / pa + angles[1] / pb, 8.5 + MANUAL[5] + phase[0])
    assert math.isclose(angles[1] / pb + angles[2] / pc, 8.5 + MANUAL[8] + phase[1])
    trace, n = dyn.integrate(m, 1, 0.02, phase)
    assert len(trace) > 20
    take = np.linspace(0, len(trace) - 1, 12, dtype=int)
    ref = np.column_stack(m.contact(trace[take, 1:4]))
    np.testing.assert_allclose(trace[take, 7:], ref, atol=1e-9, rtol=2e-10)
    # Reconstruct every free-rotor update without stepping the C code.
    ib, ic = m.inertia
    dt = trace[1, 0]
    decay = math.exp(-abs(duty.load / EV_TO_PN_NM) * duty.pitch / pc * dt / ic)
    tb = trace[:, 12] + trace[:, 18]
    tc = trace[:, 19]
    v = trace[:-1, 4] + 0.5 * dt * tb[:-1] / ib
    w = trace[:-1, 5] + 0.5 * dt * tc[:-1] / ic
    np.testing.assert_allclose(np.diff(trace[:, 2]), dt * v, atol=2e-15)
    np.testing.assert_allclose(np.diff(trace[:, 3]), dt * 0.5 * w * (1 + decay), atol=2e-15)
    np.testing.assert_allclose(trace[1:, 4], v + 0.5 * dt * tb[1:] / ib, atol=1e-15)
    np.testing.assert_allclose(trace[1:, 5], w * decay + 0.5 * dt * tc[1:] / ic, atol=1e-15)
    assert trace[-1, 6] == pytest.approx(0.5 * ic * np.sum(w * w) * (1.0 - decay**2), rel=1e-10)
    phase_error, forces = dyn.diagnostics(m, trace)
    np.testing.assert_allclose(phase_error[0, :2], phase, atol=1e-13)
    expected = np.linalg.norm(ref[:, 1:4] - ref[:, 8:11], axis=1) * EV_PER_ANGSTROM_TO_NN
    np.testing.assert_allclose(forces[take, 1], expected, atol=1e-10)
    if len(trace) == n + 1:
        assert trace[-1, 1] - trace[0, 1] == pytest.approx(sign * pa)
        assert dyn.summarize(m, trace, n)["energy_error_fraction"] < 0.005


def test_accounting_and_refinement(domain):
    train = dyn.build(domain, MANUAL)
    coarse, trace = dyn.simulate(train, pitches=1, dt=0.02)
    finer, _ = dyn.simulate(train, pitches=1, dt=0.01)
    assert coarse["status"] == finer["status"] == "completed"
    assert coarse["accurate"] and finer["accurate"]
    assert finer["energy_error_fraction"] < coarse["energy_error_fraction"]
    assert abs(coarse["delivery_fraction"] - finer["delivery_fraction"]) < 0.0005
    assert coarse["delivery_fraction"] == pytest.approx(
        coarse["load_work_ev"] / (coarse["positive_work_ev"] + max(0.0, -coarse["delta_energy_ev"]))
    )
    broken = trace.copy()
    broken[-1, 6] += 1.0
    result = dyn.summarize(train, broken, len(trace) - 1)
    assert not result["accurate"] and not result["admissible"] and result["credit"] == 0.0
    broken = trace.copy()
    broken[-1, 20] = 0.6
    assert dyn.summarize(train, broken, len(trace) - 1)["status"] == "collision"
    broken = trace.copy()
    broken[-1, 3] += train.periods[-1]
    assert dyn.summarize(train, broken, len(trace) - 1)["status"] == "slipped"
    with pytest.raises(ValueError, match="Truncated"):
        dyn.summarize(train, trace[:-1], len(trace) - 1)


def test_tied_prior_and_gradient():
    from nanollm.transmission import play

    rows = [np.arange(n, dtype=float) for n in (2, 2, 9, 7, 16)]
    joint = play.combine(rows, rows)
    assert [len(x) for x in joint] == [2, 2, 2, 9, 7, 16, 9, 7, 16]
    np.testing.assert_array_equal(joint[1], rows[0] + rows[1])
    with pytest.raises(ValueError):
        play.combine(rows, [rows[2], *rows[1:]])
    c = play.plan()
    p = c["search"]
    options = [tuple(range(len(v))) for v in joint]
    player = play.Player(options, [np.zeros_like(x) for x in joint], p)
    random = np.random.default_rng(189)
    samples, who = player.sample(random)
    assert len(samples) == 2 * p["duels"]
    assert set(who) == {0}
    assert all(x in m for row in samples for x, m in zip(row, options, strict=True))
    initial = [x.copy() for x in player.snapshots[0]]
    player.update([[0] * 9, [1] * 9], [1.0, -1.0])
    for old, new, history in zip(
        initial, play.probabilities(player.scores, p), player.snapshots[0], strict=True
    ):
        np.testing.assert_array_equal(old, history)
        assert new[0] > old[0] and new[1] < old[1]
        assert np.isclose(sum(new), 1.0) and min(new) >= p["exploration"] / len(new)


def test_challenges_and_ties():
    from nanollm.transmission import play

    cfg = play.plan()
    all_cases = play.panel(cfg["test"], "test")
    assert len(all_cases) == 24
    assert sum(d.cold for d in all_cases) == 6
    assert {d.start for d in all_cases} == set(range(1, 16, 2))
    subset = play.panel(cfg["test"], "refine")
    assert len(subset) == 6 and set(subset) < set(all_cases)
    assert subset == play.panel(cfg["test"], "endurance")
    qualify = play.panel(cfg["selection"], "qualify")
    assert len(qualify) == 8 and all(d.start % 2 == 0 for d in qualify)
    assert len(play.panel(cfg["selection"], "cycle")) == 4
    assert not {d.load for d in qualify} & {d.load for d in all_cases}
    a = [dict(status="completed", admissible=True, credit=0.8)]
    b = [dict(status="unseated", admissible=False, credit=0.0)]
    assert play.duel(a, b) == -play.duel(b, a) > 0 and play.duel(a, a) == 0
    assert play.ranking([8], a) < play.ranking([5], b)
    assert play.ranking([5], a) < play.ranking([8], a)


def test_replay_rejects_different_work_or_cases(tmp_path, domain):
    import json

    from nanollm.transmission import play

    duty = dyn.Duty()
    settings = {"pitches": 1, "dt": 0.02}
    trial = tmp_path / "batch.json"

    class Serial:
        @staticmethod
        def map(fn, jobs, chunksize):
            return [
                dyn.simulate(dyn.build(domain, move, case), count, dt)[0]
                for move, case, count, dt in jobs
            ]

    args = trial, ["test", 1], [MANUAL], [duty], settings
    original = play.trial(*args, Serial())
    assert play.trial(*args, None) == original
    with pytest.raises(ValueError, match="Changed"):
        play.trial(*args[:3], [dyn.Duty(start=1)], settings, None)
    bad = json.loads(trial.read_bytes())
    bad["rows"][0][0]["positive_work_ev"] += 1.0
    bad["sha256"] = play.replay.fingerprint(bad["rows"])
    trial.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="Inconsistent"):
        play.trial(*args, None)


def test_portable_chain_and_connectivity(tmp_path, domain):
    from nanollm.transmission import export

    out = tmp_path / "idler"
    info = export.build(domain, out, MANUAL, dyn.Duty(), pitches=1, dt=0.02)
    train, arrays, trace, doc = export.verify(domain, out)
    assert trace.shape[1] == len(dyn.COLUMNS)
    assert tuple(doc["program"]) == MANUAL
    assert info["positions"] == "seated"
    with pytest.raises(FileExistsError):
        export.build(domain, out, dyn.CENTER, dyn.Duty())
    total = sum(info["counts"])
    positions = arrays["positions_angstrom"]
    assert np.array_equal(arrays["part_sizes"], info["counts"])
    xyz = (out / "train.xyz").read_text().splitlines()
    mol = (out / "train.mol").read_text().splitlines()
    assert int(xyz[0]) == total == len(xyz) - 2 == len(positions)
    n = mol.index("M  V30 BEGIN ATOM")
    end = mol.index("M  V30 END ATOM")
    assert end - n - 1 == total
    assert [line.split()[3:7] for line in mol[n + 1 : end]] == [line.split() for line in xyz[2:]]
    coords = np.array([line.split()[1:] for line in xyz[2:]], float)
    np.testing.assert_allclose(coords, positions, atol=6e-11, rtol=0)
    bonds = (
        np.array(
            [
                line.split()[-2:]
                for line in mol[mol.index("M  V30 BEGIN BOND") + 1 : mol.index("M  V30 END BOND")]
            ],
            int,
        )
        - 1
    )
    np.testing.assert_array_equal(bonds, arrays["bonds"])
    assert len(train.rotors) == 3
    assert (arrays["source_index"] < 0).any()
    (out / "train.xyz").write_text("bad\n")
    with pytest.raises(ValueError, match="changed transmission"):
        export.verify(domain, out)


def test_viewer_preserves_three_load_maxima_and_contact_angle(domain):
    from nanollm.transmission.view import samples

    train = dyn.build(domain, MANUAL)
    record, trace = dyn.simulate(train, 1, 0.02)
    series, jumps = samples(train, trace, bins=80)
    assert len(series) < len(trace) / 2
    assert series[0, 0] == 0.0 and series[-1, 0] == trace[-1, 0]
    assert np.all(np.diff(series[:, 0]) > 0.0)
    for j, index in enumerate(jumps):
        assert series[index, j + 4] == record["reaction_peaks_nn"][j]
    left, middle, right, angle = series[:, 4:8].T
    np.testing.assert_allclose(
        left**2 + right**2 + 2 * left * right * np.cos(np.radians(angle)), middle**2, atol=1e-11
    )


def test_recreate_an_installation_from_the_frozen_case_number():
    import argparse

    from nanollm import commands
    from nanollm.transmission import export, play

    parser = commands.configure(argparse.ArgumentParser(), "idler")

    def read(*args):
        return export.operating_point(
            parser.parse_args(["out", "--policy", "model_play", *args]), {"label": "fixed"}
        )

    assert read() == (dyn.Duty(), {}, {"label": "fixed"})
    assert read("--pitch", "33", "--cold", "--dt", "0.01")[:2] == (
        dyn.Duty(pitch=33, cold=True),
        {"dt": 0.01},
    )
    duty, timing, source = read("--case", "3", "--stage", "endurance")
    assert timing == dict(dt=0.005, pitches=64)
    assert source["label"] == "fixed" and source["case"] == 3 and source["stage"] == "endurance"
    assert duty == play.panel(play.plan()["test"], "test")[15]
    assert duty.cold and duty.start == 15 and duty.load == -840 and duty.pitch == 53
    assert read("--case", "15")[0] == duty
    for args in (
        ("--case", "-1"),
        ("--case", "6", "--stage", "refine"),
        ("--stage", "test"),
        ("--case", "3", "--cold"),
        ("--case", "0", "--dt", "0.005"),
    ):
        with pytest.raises(ValueError):
            read(*args)


def test_edited_idler_receipt(tmp_path, domain):
    from nanollm.transmission import export, play

    path = tmp_path / "modified.json"
    src = export.Path("reports/idler.json")
    cmd, meta = export.select(src, "model_play")
    assert meta["label"] == "model_play-87881" and cmd[1] == 59
    doc = play.load(src)
    doc["selection"]["programs"][meta["label"]][2] += 1
    play.atomic_json(path, doc)
    with pytest.raises(ValueError, match="Changed selection"):
        export.select(path, "model_play")
