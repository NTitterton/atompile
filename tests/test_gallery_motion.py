"""Keep the seating correction, direction, stopped states and units in gallery replays."""

import json
import math

import numpy as np
import pytest

from scripts.workshop import gallery_motion as clip


def toy():
    # Rotate the follower backwards and retain the offset after seating.
    x = np.zeros((1066, 14))
    t = np.arange(len(x)) * 0.00125
    x[:, 0] = t
    x[:, 1] = 0.02 * t
    phase = 0.03
    x[:, 2] = clip.BIAS + phase * math.tau / 16 - 0.01 * t
    x[:, 5] = t * 0.023
    x[555, 8] = 0.5
    row = dict(
        initial_phase_teeth=phase,
        steps=len(x) - 1,
        dt_ps=0.00125,
        status="slipped",
        elapsed_ps=t[-1],
        driver_turns=x[-1, 1] / math.tau,
        follower_turns=(x[-1, 2] - x[0, 2]) / math.tau,
        load_work_ev=x[-1, 5],
        peak_reaction_nn=0.5 * clip.EV_PER_ANGSTROM_TO_NN,
    )
    return x, row


def test_frozen_motion():
    cfg = clip.config()
    assert cfg["observations"] == {"service-motion": 12, "crossed-motion": 6}
    assert cfg["columns"] == ["time_ps", "driver_rad", "follower_from_pose_rad", "load_work_eV"]
    assert cfg["support_nN"] == 8 and cfg["supply_cap_eV"] == 80
    assert (clip.SAMPLES - 1) * clip.STRIDE * cfg["dt_ps"] == 672


def test_sampling():
    trace, row = toy()
    signature, samples = clip.compact(trace, row)
    assert len(signature) == 64
    assert len(samples) == 3
    assert samples[0] == pytest.approx([0, 0, 0.03 * math.tau / 16, 0])
    assert samples[-1][0] == row["elapsed_ps"]
    assert samples[1][0] == 1050 * 0.00125
    assert samples[-1][1] == row["driver_turns"] * math.tau
    assert samples[-1][2] - samples[0][2] == pytest.approx(row["follower_turns"] * math.tau)
    same, rows = clip.compact(trace.copy(), row)
    assert samples == rows and signature == same
    trace[555, 8] = 0
    with pytest.raises(ValueError):
        clip.compact(trace, row)


def test_invalid_and_unseated():
    x, row = toy()
    with pytest.raises(ValueError):
        clip.compact(None, row)
    row.update(status="unseated", steps=0)
    assert clip.compact(None, row) == (None, [])
    with pytest.raises(ValueError):
        clip.compact(x, row)
    x, row = toy()
    x[14, 1] = np.nan
    with pytest.raises(ValueError):
        clip.compact(x, row)


def test_compare_includes_both_timesteps():
    x, row = toy()
    stamp, frames = clip.compact(x, row)
    raw = dict(scalar=clip.sha(clip.encode(row)), trajectory=stamp, samples=frames)
    coarse = dict(ok=False, rejected=[], blocked=True)
    fine = dict(
        ok=False, rejected=["completed"], blocked=False, supply_eV=None, mean_torque_pN_nm=None
    )
    shot = clip.compare(raw, row, coarse, fine)
    assert shot["failures_5fs"] == ["supply"]
    assert shot["failures_1_25fs"] == ["completed"]
    with pytest.raises(ValueError):
        clip.compare(raw, dict(row, status="collision"), coarse, fine)
    with pytest.raises(ValueError):
        clip.compare(dict(raw, samples=frames[:-1]), row, coarse, fine)


def test_repeat_receipt(tmp_path):
    path = tmp_path / "samples.json"
    raw = clip.encode(dict(plan=clip.PIN))
    clip.once(path, raw, False)
    with pytest.raises(FileExistsError):
        clip.once(path, raw, False)
    clip.once(path, raw, True)
    assert json.loads(clip.stamp(path))["sha256"] == clip.sha(raw)
    with pytest.raises(ValueError):
        clip.once(path, b"different", True)
