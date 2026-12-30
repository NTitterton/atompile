"""Check the extra timestep on an analytic example and both-pass accounting."""

import numpy as np
import pytest

from nanollm.workshop import indexed_refinement as a


def test_known_velocity_and_both_orders():
    grid = np.zeros(a.sim.shape(1, 1))
    e = np.linspace(-0.35, 0.35, grid.shape[1])
    grid[:, :, 0] = 50 * e**2
    grid[:, :, 4] = -100 * e / (np.pi / 4)
    grid[:, :, 5] = -100 * e / (np.pi / 8)
    grid[:, :, 2] = -(grid[:, :, 4] + grid[:, :, 5]) / 81.5
    grid[:, :, 6:] = 1.2
    view = a.sim.convert(grid)
    settings = np.array([350.0, 950.0, 925 / a.sim.t.TORQUE, a.sim.t.FORCE, a.sim.t.TORQUE])
    with pytest.raises(ValueError):
        a.trace(view, settings[:4])
    with pytest.raises(ValueError):
        a.trace(view[::2], settings)
    x = a.trace(view, settings)
    np.testing.assert_array_equal(x, a.trace(view, settings, True))
    # Under a preloaded spring all moving starts deliver the nominal torque.
    moving = np.arange(128) % 4 < 2
    np.testing.assert_allclose(x[moving, 11], 925, atol=0.004)
    np.testing.assert_array_equal(a.score.admitted(x)[moving], True)


def test_count_false_positives_after_combining():
    x = np.zeros((1, 128, a.sim.WIDTH))
    x[0, :, [0, 2, 3, 4, 6, 8, 10, 11, 12, 13, 14]] = 1
    y = x.copy()
    x[0, 2, 2] = 2
    y[0, 3, 2] = 2
    y[0, 6, 2] = 2
    known = {p: np.ones((1, 128), dtype=bool) for p in a.score.old.PANELS}
    known["5fs"][0, 2] = False
    known["1.25fs"][0, 6] = False
    known["1.25fs"][0, 80] = False
    row = dict.fromkeys([*a.score.SIGNALS, "late", "throughput"], 1.0)
    details = {p: [[row] * 128] for p in known}
    report = a.comparison(x, y, (known, details), ["gear"])["paired"]
    assert report["both"]["combined"]["both"] == 124
    assert report["speed"]["combined"]["false_pass"] == 1
    assert report["speed"]["combined"]["false_reject"] == 1
    assert report["torque"]["combined"]["false_reject"] == 0
    with pytest.raises(ValueError):
        a.comparison(x, y[:, 1:], (known, details), ["gear"])
