"""Reconstruct damped velocities without using a drag coefficient."""

from pathlib import Path

import numpy as np
import pytest

from atompile import brake


@pytest.fixture
def kernel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import brake_trace

    return brake_trace


def mini():
    dt = 0.02
    inertia = 4.0
    first = np.array([2.0, -1.0, 3.0, 1.0])
    last = first * 0.7
    y = np.r_[0.0, np.cumsum(dt * (first + last) / 2)]
    contact = np.r_[0.0, (first[1:] - last[:-1]) * inertia / dt, 0.0]
    speed = np.r_[first[0], (first[1:] + last[:-1]) / 2, last[-1]]
    loss = float(0.5 * inertia * np.sum(first**2 - last**2))
    return y, speed, contact, inertia, dt, loss


def test_contact_impulses(kernel):
    y, s, c, inertia, dt, loss = mini()
    for sign in (1, -1):
        check, delta = kernel.integrated(y, s, c, inertia, dt, sign)
        result = brake.components(
            inertia_ev_ps2=inertia,
            drag_ev_ps=float(-np.log(0.7) * inertia / dt),
            step_ps=dt,
            steps=len(y) - 1,
            advance_rad=float(sign * y[-1]),
            work_eV=loss,
        )
        assert check == pytest.approx(result)
        assert delta < 1e-14


def test_corrupt_drift(kernel):
    y, s, c, inertia, dt, _ = mini()
    with pytest.raises(ValueError, match="Invalid"):
        kernel.integrated(y, s, c[:-1], inertia, dt, 1)
    c[3] -= 0.1
    with pytest.raises(ValueError, match="drift"):
        kernel.integrated(y, s, c, inertia, dt, 1)
