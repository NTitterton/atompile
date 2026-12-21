"""Keep the terminal observation and the extrema between controller samples separate."""

import importlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from nanollm.transmission import governor as gv


@pytest.fixture
def trace(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("governor_trace")


def sample():
    # Three sample windows. The first near-miss is invisible at integer times.
    t = np.zeros((13, len(gv.COLUMNS)))
    t[:, 0] = np.arange(13) / 4
    t[:, 1] = t[:, 0] / 8
    t[:, 3] = 1 / 8
    t[:, 4] = -1 / 32
    t[1:4, 13] = [0.30, 0.32, 0.29]
    t[7:11, 13] = [-0.31, -0.32, -0.34, -0.30]
    t[:, 12] = 0.75
    t[6, 12] = 0.69
    t[2, 7] = 0.5
    t[9, 14] = -0.25
    t[:-1, -1] = 1
    ctrl = gv.Governor(1.0, 25, 0)
    cost = t[-1, 1] * 405 / EV_TO_PN_NM
    m = dict(
        steps=12,
        readings=3,
        dt_ps=0.25,
        controller=asdict(ctrl),
        gain=1.0,
        bias_torque_pn_nm=405,
        ratio=0.25,
        target_driver_rad_ps=1 / 8,
        spring_ev_a2=3,
        damping_ev_ps_a2=0.6,
        elapsed_ps=3.0,
        action_sha256=gv.signature([1, 1, 1]),
        peak_phase_teeth=0.34,
        min_r_over_sigma=0.69,
        peak_reaction_nn=0.75 * EV_PER_ANGSTROM_TO_NN,
        peak_driver_nn=0.5 * EV_PER_ANGSTROM_TO_NN,
        peak_follower_nn=0.75 * EV_PER_ANGSTROM_TO_NN,
        final_driver_rad_ps=1 / 8,
        final_follower_rad_ps=-1 / 32,
        load_work_ev=0,
        mount_heat_ev=0,
        positive_work_ev=cost,
        net_work_ev=cost,
    )
    return t, m


def test_between_ticks_and_boundary_ownership(trace):
    t, m = sample()
    y = trace.reduce_trace(t, m)
    d = trace.check_episode(y, m)
    assert len(y) == 4
    assert list(d["time_ps"]) == [0, 1, 2, 3]
    assert list(d["first_over_tick"]) == [2, 3, 1, -1]
    assert list(d["over_count"]) == [1, 2, 1, 0]
    assert list(d["excursions"]) == [1, 1, 0, 0]
    assert list(d["next_gain"]) == [1, 1, 1, 0]
    assert list(d["peak_phase_tick"]) == [2, 4, 1, 0]
    assert d["max_phase_teeth"][0] == 0.32 > d["phase_teeth"][1]
    assert d["min_clearance"][1] == 0.69
    assert d["peak_follower_nn"][2] == m["peak_follower_nn"]


def test_reject_incomplete_or_modified_trajectories(trace):
    t, m = sample()
    y = trace.reduce_trace(t, m)
    for k in (
        "next_gain",
        "first_over_tick",
        "positive_input_ev",
        "min_clearance",
        "driver_rad_ps",
    ):
        bad = y.copy()
        bad[1, trace.NAMES.index(k)] = -1e3
        with pytest.raises(ValueError):
            trace.check_episode(bad, m)
    t[2, -1] = 0.99
    with pytest.raises(ValueError, match="Controller"):
        trace.reduce_trace(t, m)
    with pytest.raises(ValueError, match="size"):
        trace.reduce_trace(t[1:], m)


def test_schedule_is_exactly_the_frozen_launch_grid(trace):
    records = trace.inputs(Path("reports"))
    schedule = list(trace.paths(records))
    assert len({k for k, _, _ in schedule}) == len(schedule) == 144
    assert {r["run"]["dt_ps"] for _, _, r in schedule} == {0.01, 0.005}
    assert {r["run"]["readings"] for _, _, r in schedule} == {4800}
    assert sum(r["run"]["steps"] for _, _, r in schedule) == 103680000


def test_phase_timing_including_hidden_peaks(trace):
    timing = importlib.import_module("governor_events")
    t, m = sample()
    d = trace.check_episode(trace.reduce_trace(t, m), m)
    result = timing.events(d, 0.25, 0.5)
    assert result["first_ps"] == 0.5
    assert result["band"] == "first_pitch"
    assert result["over_ps"] == 1.0
    assert result["first_sample_ps"] == 2
    assert result["peak_ps"] == 2.25
    assert result["signed_peak_teeth"] == -0.34
    assert result["sample_peak_teeth"] == 0.32
    assert result["unseen"] == 1
    assert result["excursions"] == 2
    assert result["outside_readings"] == 1
    assert timing.events(d, 0.25, 0.1)["band"] == "rest_of_first_driver_turn"
    assert timing.events(d, 0.25, 0.05)["band"] == "later"
    d["excursions"][0] = 0
    with pytest.raises(ValueError, match="crossings"):
        timing.events(d, 0.25, 0.5)


def test_phase_counts_agree_with_raw_ticks(trace):
    timing = importlib.import_module("governor_events")
    t, m = sample()
    # Exhaust all paths across two boundaries and the first step after the second.
    for bits in range(512):
        high = np.r_[False, (bits & (1 << np.arange(9))) > 0, np.zeros(3, bool)]
        t[:, 13] = high * 0.305
        d = dict(zip(trace.NAMES, trace.reduce_trace(t, m).T, strict=True))
        r = timing.events(d, 0.25, 0.5)
        groups = []
        for i in np.flatnonzero(high):
            if not high[i - 1]:
                groups.append([])
            groups[-1].append(i)
        assert r["excursions"] == len(groups)
        assert r["unseen"] == sum(all(i % 4 for i in g) for g in groups)
        assert r["first_ps"] == (groups[0][0] / 4 if groups else None)
        assert r["over_steps"] == high.sum()
        assert r["over_ps"] == high.sum() / 4


def test_resolution_comparison_is_paired(trace):
    timing = importlib.import_module("governor_events")
    rows = []
    for _, job, entry in trace.paths(trace.inputs(Path("reports"))):
        row = trace.measurements.flatten(timing.label(job, entry), entry)
        hit = "phase" in row["failures"]
        rows.append(
            dict(
                row,
                excursions=int(hit),
                band="later" if hit else None,
                first_ps=1900 + 100 * row["dt_ps"] if hit else None,
                over_ps=1 if hit else 0,
                signed_peak_teeth=-row["peak_phase_teeth"],
            )
        )
    result = timing.compare(rows[::-1])
    assert result["crossings_both"] == result["same_sign"] == result["same_band"] == 26
    assert result["max_first_difference_ps"] == 0.5
    assert result["crossings_one"] == 0
    with pytest.raises(ValueError, match="Missing paired"):
        timing.compare(rows[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        timing.compare(rows + [rows[0]])
