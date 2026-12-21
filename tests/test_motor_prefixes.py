"""A prefix has its own work target and settled-speed interval, including cold starts."""

import runpy

import pytest
from test_torque import pair

from nanollm.gears import duty, dynamics
from nanollm.gears.parts import LIBRARY
from nanollm.gears.tandem import Mount
from nanollm.transmission import coupled

timing = runpy.run_path("scripts/check_motor_prefixes.py")


@pytest.mark.skipif(
    not coupled.LIBRARY.exists() or not LIBRARY.exists(), reason="Build gear kernels"
)
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("cold", [False, True])
def test_prefix_truncation_and_early_stop(sign, cold, monkeypatch):
    monkeypatch.setattr(dynamics, "initialize", lambda *_: 0.01)
    args = pair(), Mount(40, 0.2, 0), duty.Duty((sign * 1e-8,), 32, dt_ps=0.02)
    full, trace = coupled.run(*args, pitches=16, cold=cold, record=True)
    for length in (4, 8):
        result = timing["prefix"](full, trace, length)
        short, _ = coupled.run(*args, pitches=length, cold=cold)
        timing["compare"](result, short)
        assert result["steps"] == min(full["steps"], short["requested_steps"])
        assert result["ideal_work_ev"] == pytest.approx(full["ideal_work_ev"] * length / 16)
        with pytest.raises(ValueError, match="Different"):
            timing["compare"](result, dict(short, credit=2.0))
    with pytest.raises(ValueError, match="shorter"):
        timing["prefix"](full, trace, 16)


def test_unseated_is_always_a_failure():
    result = dict(
        requested_steps=32,
        pitches=16,
        status="unseated",
        steps=0,
        failures=["unseated"],
        admissible=False,
        ideal_work_ev=0.25,
    )
    prefix = timing["prefix"](result, None, 8)
    assert not prefix["admissible"] and prefix["ideal_work_ev"] == 0.125
    assert result["ideal_work_ev"] == 0.25


def test_count_late_loss_separately_from_recovery():
    series = [
        ([], [], ["settled", "support"]),
        (["phase"], ["phase"], ["phase"]),
        (["ratio"], [], []),
        (["throughput"], ["throughput"], []),
    ]
    counts = timing["transitions"](series)
    assert [counts[k] for k in ("four", "one", "two")] == [1, 2, 2]
    assert counts["late"] == counts["recovered"] == counts["lost_after_four"] == 1
    assert counts["recovered_reasons"] == {"throughput": 1}
    assert counts["late_reasons"] == {"settled": 1, "support": 1}
