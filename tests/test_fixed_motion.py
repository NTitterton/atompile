"""Round trip sampled shaft trajectories without a trained model or simulator."""

from __future__ import annotations

import math

import numpy as np
import pyarrow as pa
import pytest
from test_torque import pair

from atompile.ase import iter_fixed_torque
from nanollm.gears import dynamics
from nanollm.rival import drawings, game
from nanollm.transmission.torque import COLUMNS

pytest.importorskip("ase")
from ase import units  # noqa: E402
from ase.io import read, write  # noqa: E402


class Source(dict):
    def batches(self, key, split, *, offset=0, take=None):
        assert split == "test"
        yield from pa.Table.from_pylist(self[key]).slice(offset, take).to_batches(max_chunksize=2)


def recorded(sign=1, cold=False):
    hardware = pair()
    a, b = hardware.driver, hardware.follower
    lib = drawings.Drawings({("S8", 0): a, ("H16", 59): b})
    name = ("cold" if cold else "warm") + ("_forward" if sign == 1 else "_reverse")
    s = dict(start=7, span=-0.9, axial=0.67, load=-0.13, pitch=0.22, diameter=0.32)
    case = game.Installation(**s).trials()[game.MODES.index((sign, cold))]
    key = dict(id="test.0000", design="trained")
    p = dict(
        **key, build=dict(driver=0, follower=59, span=81.5, axial=-5.75, clock=5), installation=s
    )
    clock = (5 - 7) % 16
    chosen = dict(**key, case=name)
    record = dict(
        **chosen,
        driver_start=7,
        clock=clock,
        span_angstrom=81.5 + case["span_delta"],
        axial_angstrom=-5.75 + case["axial_delta"],
        pitch_ps=case["pitch_ps"],
        cold=cold,
        scale=case["scale"],
        load_pn_nm=case["load_pn_nm"],
        torque_pn_nm=case["load_pn_nm"] / 2,
        driver_inertia_ev_ps2=a.inertia * dynamics.INERTIA_CONVERSION,
        follower_inertia_ev_ps2=b.inertia * dynamics.INERTIA_CONVERSION,
        dt_ps=0.005,
        initial_phase_teeth=0.125,
        steps=9,
        elapsed_ps=0.045,
        pitches=1,
        status="slipped",
        admissible=False,
        motion_start=1,
        samples=3,
        load_work_ev=2.0,
    )
    # Synthetic unequal sample intervals. Finish after an intentionally large phase excursion.
    rates = sign * a.period / case["pitch_ps"]
    motion = []
    for j, step in enumerate([0, 2, 9]):
        u, v = (rates, -0.5 * rates) if not j else (1.6 * rates, 0.22 * rates)
        if cold and j == 0:
            u = v = 0.0
        x = j * sign * 0.012
        beta = math.pi + b.period * (clock + 0.5)
        y = beta + (0.125 + 0.1 * j * j) * b.period - 0.5 * x
        values = (
            step * 0.005,
            x,
            y,
            u,
            v,
            float(j),
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.97,
            0.125 + 0.1 * j * j,
        )
        motion.append(dict(**chosen, step=step, **dict(zip(COLUMNS, values, strict=True))))
    record.update(
        driver_turns=x / math.tau, follower_turns=(y - motion[0]["follower_rad"]) / math.tau
    )
    db = Source(panels=[p], measurements=[record], motion=[dict(motion[0], design="rule"), *motion])
    return db, lib, name


@pytest.mark.parametrize(("sign", "cold"), game.MODES)
def test_shaft_coordinates_and_rates(sign, cold, tmp_path):
    db, lib, name = recorded(sign, cold)
    replay = list(iter_fixed_torque(db, lib, "test.0000", case=name))
    assert len(replay) == 3
    m = db["measurements"][0]
    for (atoms, bonds), row in zip(replay, db["motion"][1:], strict=True):
        assert atoms.calc is None and not atoms.pbc.any() and atoms.info["status"] == "slipped"
        assert atoms.info["time_ps"] == row["time_ps"]
        assert atoms.info["step"] == row["step"]
        np.testing.assert_array_equal(bonds, [[0, 1], [0, 2], [3, 4], [3, 5]])
        positions = pair().place(
            (
                row["driver_rad"] + 7 * math.pi / 4,
                row["follower_rad"],
                m["span_angstrom"],
                m["axial_angstrom"],
            )
        )
        np.testing.assert_allclose(
            atoms.positions, np.vstack([v.xyz for v in positions]), atol=1e-12
        )
        vel = 1000 * units.fs * atoms.get_velocities()
        for block, center, k in (
            (slice(3), [0, 0, 0], "driver"),
            (slice(3, None), [m["span_angstrom"], 0, m["axial_angstrom"]], "follower"),
        ):
            expect = np.cross([0, 0, row[k + "_rad_ps"]], atoms.positions[block] - center)
            np.testing.assert_allclose(vel[block], expect, atol=1e-14)
        expected = sum(
            m[k + "_inertia_ev_ps2"] * row[k + "_rad_ps"] ** 2 / 2 for k in ("driver", "follower")
        )
        assert atoms.get_kinetic_energy() == pytest.approx(expected, rel=2e-8, abs=1e-18)
    assert not np.shares_memory(replay[0][1], replay[1][1])
    path = tmp_path / "signed.extxyz"
    write(path, [r[0] for r in replay])
    last = read(path)
    np.testing.assert_allclose(last.positions, atoms.positions, atol=1e-8)
    np.testing.assert_allclose(last.get_velocities(), atoms.get_velocities(), atol=1e-8)
    assert last.info["design"] == "trained"


@pytest.mark.parametrize(
    "table,index,change",
    [
        ("measurements", 0, {"motion_start": 0}),
        ("measurements", 0, {"status": "unseated"}),
        ("measurements", 0, {"samples": 4}),
        ("measurements", 0, {"driver_start": 6}),
        ("measurements", 0, {"driver_inertia_ev_ps2": 1.0}),
        ("motion", 2, {"time_ps": 0.0}),
        ("motion", 2, {"driver_rad": 0.22}),
        ("motion", 2, {"driver_rad_ps": math.nan}),
        ("motion", 3, {"design": "original"}),
        ("motion", 1, {"follower_rad_ps": 0.39}),
    ],
)
def test_wrong_join_or_geometry_fails_before_first_sample(table, index, change):
    db, lib, name = recorded()
    db[table][index].update(change)
    with pytest.raises(ValueError):
        next(iter_fixed_torque(db, lib, "test.0000", case=name))


def test_ambiguous_and_missing_launch():
    db, lib, _ = recorded()
    db["measurements"] *= 2
    with pytest.raises(ValueError, match="found 2"):
        next(iter_fixed_torque(db, lib, "test.0000"))
    with pytest.raises(ValueError, match="found 0"):
        next(iter_fixed_torque(db, lib, "test.0010"))


def test_stream_all_starts_and_reject_gaps():
    from atompile.fixed_motion import frames, launches

    db, lib, _ = recorded()
    db["motion"] = []
    db["measurements"] = []
    for sign, cold in game.MODES:
        other, _, _ = recorded(sign, cold)
        m = other["measurements"][0]
        m["motion_start"] = len(db["motion"])
        if m["case"] == "cold_forward":
            m.update(status="unseated", samples=0)
        else:
            db["motion"].extend(other["motion"][1:])
        db["measurements"].append(m)
    counts = [len(list(frames(lib, *entry))) for entry in launches(db)]
    assert counts == [3, 3, 0, 3]
    db["motion"].append(db["motion"][-1])
    with pytest.raises(ValueError, match="extra sample"):
        list(launches(db))
    db["motion"].pop()
    db["measurements"][1]["motion_start"] = 4
    with pytest.raises(ValueError, match="invalid motion offset"):
        list(launches(db))
