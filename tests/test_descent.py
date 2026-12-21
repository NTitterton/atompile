import numpy as np
import pytest

from nanollm.gears.descent import descend
from nanollm.gears.stationary import Transform, springs


def test_limited_steps_reduce_energy_without_moving_support():
    xyz = np.array([[1.0, 0.0, 0.0], [1.2, 0.1, 0.0], [1.8, 0.4, -1.0]])
    mask = np.array([True, False, False])
    transform = Transform(springs(xyz, np.array([[0, 1], [1, 2]]), [], mask))

    def energy(x):
        return float(9 * np.sum(x * x)), -18 * x

    y, trace, accepted = descend(energy, xyz, mask, transform)
    assert len(accepted) == 24
    assert np.array_equal(xyz[mask], y[mask])
    idx, steps = np.array(accepted).T
    assert steps.max() <= 0.0200000001
    assert (np.diff(trace[np.r_[0, idx.astype(int)], 0]) < 0).all()
    assert np.linalg.norm(y[1:] - xyz[1:], axis=1).max() <= 24 * 0.02 + 1e-12
    assert np.isclose(trace[-1, 0], energy(y)[0])
    with pytest.raises(ValueError):
        descend(energy, xyz, mask, transform, radius=0.06)


def test_backtracking_rejects_uphill_steps():
    start = np.array([[1.0, 0.0, 0.0], [0.0001, 0.0, 0.0]])
    mask = np.array([True, False])
    change = Transform(springs(start, np.array([[0, 1]]), [], mask))

    def energy(x):
        return float(1.0e5 * x[1, 0] ** 2), -2.0e5 * x

    _, trace, steps = descend(energy, start, mask, change, steps=1)
    assert len(trace) > 2 and steps[0][0] == len(trace) - 1
    assert trace[-1, 0] < trace[0, 0] < trace[1, 0]
    with pytest.raises(ValueError, match="exhausted"):
        descend(lambda x: (energy(x)[0], -energy(x)[1]), start, mask, change, steps=1)
