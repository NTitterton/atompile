"""Check scoring on a truncated trace against an independent short integration."""

import runpy

import numpy as np
import pytest
from test_torque import pair

from nanollm.gears import duty, dynamics
from nanollm.gears.parts import LIBRARY
from nanollm.gears.tandem import Mount
from nanollm.transmission import coupled

timing = runpy.run_path("scripts/commission_timing.py")


def test_both_signs_strict_tracking_bound():
    q = timing["first_excursion"]
    trace = np.zeros((5, len(coupled.COLUMNS)))
    phase = trace[:, coupled.COLUMNS.index("phase_teeth")]
    phase[:3] = [0.30, -0.30, 0.1]
    assert q(trace) is None
    phase[4] = 0.302
    assert q(trace) == 4
    phase[0] = -0.301
    assert q(trace) == 0


@pytest.mark.skipif(
    not coupled.LIBRARY.exists() or not LIBRARY.exists(), reason="Build gear kernels"
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_prefix_uses_own_target_and_second_half(sign, monkeypatch):
    monkeypatch.setattr(dynamics, "initialize", lambda *_: 0.01)
    args = pair(), Mount(40, 0.2, 0), duty.Duty((sign * 1e-8,), 32, dt_ps=0.02)
    long, trace = coupled.run(*args, pitches=96, record=True)
    assert long["status"] == "completed"
    for length in (8, 32):
        short, sub = coupled.run(*args, pitches=length, record=True)
        np.testing.assert_array_equal(trace[: len(sub)], sub)
        prefix = timing["prefix"](trace, long, length)
        timing["assess"](prefix, short)
        for name in (
            "work_vs_ideal",
            "throughput",
            "late_throughput",
            "load_work_ev",
            "delivery_fraction",
        ):
            assert prefix[name] == pytest.approx(short[name], abs=1e-11)
        with pytest.raises(ValueError, match="differs"):
            timing["assess"](prefix, dict(short, steps=0))
        with pytest.raises(ValueError, match="differs"):
            timing["assess"](prefix, dict(short, late_throughput=20.0))
    for invalid in (
        dict(long, cold=True),
        dict(long, status="slipped"),
        dict(long, requested_steps=10),
    ):
        with pytest.raises(ValueError, match="complete warm"):
            timing["prefix"](trace, invalid, 8)


def test_transitions_distinguish_early_losses():
    def row(failures):
        parts = {str(h): {"failures": v} for h, v in zip((8, 32, 96), failures, strict=True)}
        return {"policy": "recommended", "prefixes": parts}

    records = [
        row([[], ["phase"], ["phase"]]),
        row([["settled"], [], []]),
        row([[], [], ["settled"]]),
    ]
    out = timing["summarize"](records)["recommended"]
    assert out["8"] == dict(
        passes=2, failures={"settled": 1}, passed_then_failed=2, failed_then_passed=1
    )
    assert out["32"] == dict(
        passes=2, failures={"phase": 1}, passed_then_failed=1, failed_then_passed=0
    )
    assert out["96"]["failures"] == {"phase": 1, "settled": 1}
