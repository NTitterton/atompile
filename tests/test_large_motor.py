"""The long comparisons must preserve duty, installed geometry and actual shaft motion."""

import math
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

from atompile import large_motor as release
from atompile.fetch import digest
from nanollm.gears import tournament
from nanollm.transmission import coupled
from nanollm.transmission import large_motor as study


def test_time_and_load_grid():
    plan = study.read(study.PLAN)
    base = study.read(study.original.PLAN)
    assert digest(study.PLAN) == study.LOCK
    assert digest(study.original.PLAN) == plan["parent_plan_sha256"]
    assert digest(study.PARENT) == plan["parent_report_sha256"]
    setups = study.original.settings(base)
    settings = dict(machine=dict(setups=setups, programs=plan["arms"]))
    keys = list(study.original.tasks(settings["machine"]))
    assert len(keys) == len(set(keys)) == 384
    assert len([k for k in keys if k[0] == "warm"]) == 256
    for key in keys:
        op = study.request(settings, key)
        assert op.loads[0] == setups[key[1]]["load"]
        assert op.dt_ps == (0.01 if key[0] == "half" else 0.02)
        assert round(op.pitch_ps * 96 / op.dt_ps) in (720000, 1440000)
    for change in (
        dict(start=1),
        dict(pitch_ps=60),
        dict(dt_ps=0.005),
        dict(loads=(1080, 1080)),
        dict(scale=1.02),
    ):
        with pytest.raises(ValueError):
            replace(op, **change)
    with pytest.raises(ValueError):
        study.request(settings, ("cold", 0, "compact_both"))


def test_signed_load_pairing_and_conditional_statistics():
    plan = study.read(study.PLAN)
    arms = [
        [
            dict(
                setup=i,
                load_pn_nm=(-1080, -720, 720, 1080)[i // 16],
                admissible=j == 0,
                credit=float(not j),
                delivery_fraction=0.9 if not j else None,
            )
            for i in range(64)
        ]
        for j in range(2)
    ]
    sample = release.draws(plan, arms[0])
    assert sample.shape == (8192, 64)
    assert np.all(sample // 16 == np.arange(64)[None, :] // 16)
    x = release.contrast(*arms, sample)
    assert x["credit"]["interval"] == [1.0, 1.0]
    assert x["pass_rate"]["wins"] == 64
    assert x["common"]["count"] == 0
    assert x["common"]["delivery_fraction"] == [None, None]
    with pytest.raises(ValueError, match="installation"):
        release.contrast(arms[0], arms[1][::-1], sample)


def ideal():
    # Constant speed record with known turn boundaries. No simulated torques in this fixture.
    g = math.tau / 16
    samples = []
    for i in range(961):
        t = i / 10
        r = {k: 0.0 for k in coupled.COLUMNS}
        r.update(
            step=i,
            time_ps=t,
            driver_rad=g * t,
            follower_rad=math.pi + g * 0.25 - g * t / 2,
            driver_rad_ps=g,
            follower_rad_ps=-g / 2,
            load_work_ev=t,
            contact_energy_ev=-1.0,
            min_r_over_sigma=1.0,
        )
        samples.append(r)
    return dict(
        samples=samples,
        status="completed",
        steps=960,
        pitch_ps=1.0,
        dt_ps=0.1,
        target_driver_rad_ps=g,
        clock=0,
        load_pn_nm=500,
        condition="warm",
        initial_phase_teeth=0.0,
        damping_ev_ps_a2=0.1,
        spring_ev_a2=1.0,
        driver_turns=6.0,
        follower_turns=-3.0,
        halfway_follower_turns=-1.5,
        delta_contact_ev=0.0,
        final_driver_rad_ps=g,
        final_follower_rad_ps=-g / 2,
        final_velocity_angstrom_ps=0.0,
        min_travel_angstrom=0.0,
        max_travel_angstrom=0.0,
        final_travel_angstrom=0.0,
        load_work_ev=96.0,
        mount_heat_ev=0.0,
        peak_speed_ratio=1.0,
        min_r_over_sigma=1.0,
        peak_phase_teeth=0.0,
        peak_driver_nn=0.0,
        peak_follower_nn=0.0,
    )


def test_nominal_turn_windows_and_guide_peaks():
    r = ideal()
    windows = release.trajectory(r)
    assert len(windows) == 3
    assert [s["output_turns"] for s in windows] == pytest.approx([1.0] * 3)
    assert [s["load_ev"] for s in windows] == [32.0] * 3
    for key in (
        "follower_rad",
        "travel_angstrom",
        "fx_ev_a",
        "velocity_angstrom_ps",
        "load_work_ev",
        "mount_heat_ev",
    ):
        bad = ideal()
        bad["samples"][347][key] += 1.0
        with pytest.raises(ValueError):
            release.trajectory(bad)
    with pytest.raises(ValueError):
        release.trajectory(dict(r, samples=r["samples"][1:]))


def test_paired_programs_from_real_graphs():
    files = sorted((study.ROOT / "trials").glob("warm-00-*.json"))
    if (
        len(files) != 4
        or not (release.PARTS / "large_parts.parquet").exists()
        or not (release.long_drive.ROOT / "manifest.json").exists()
    ):
        pytest.skip("Requires the first four powered drives")
    settings = study.read(study.ROOT / "recipe.json")
    ref = release.paired(settings, release.long_drive.ROOT)
    parts = release.dimensions(release.PARTS)
    for file in files:
        entry = study.read(file)
        key = tuple(entry["key"])
        row = release.record(settings, key, ref[key], entry)
        [r] = pa.Table.from_pylist([row], schema=release.SCHEMA).to_pylist()
        assert row == r
        segments = release.check_row(r, settings, key, ref[key], parts)
        if r["status"] == "completed":
            assert len(segments) == 3
        wrong = dict(r, applied_torque_pn_nm=r["load_pn_nm"])
        wrong["sha256"] = tournament.fingerprint({k: v for k, v in wrong.items() if k != "sha256"})
        with pytest.raises(ValueError, match="Changed powered"):
            release.check_row(wrong, settings, key, ref[key], parts)
