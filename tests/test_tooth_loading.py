"""Test both signed equilibria, local site filtering and lossless table storage."""

import json

import numpy as np
import pytest

from nanollm.workshop import tooth_loading as t


def quadratic(sign, zero=0.057):
    lag = t.lag_grid()
    x = lag - zero
    period = np.pi / 8
    load = t.torque(sign) / t.TORQUE
    values = np.zeros((len(lag), 8))
    values[:, 0] = 0.5 * 11 * x * x + load * period * lag
    values[:, 5] = -11 * x / period - load
    values[:, 6:] = 1.0
    values[:, 4] = -load / 2 + x
    return lag, values, period


@pytest.mark.parametrize("sign", [-1, 1])
def test_balance_and_sign(sign):
    for pos in [-0.11768, 0.057, 0.13, 0.00144]:
        lag, v, p = quadratic(sign, pos)
        q = t.interpolate(lag, v[None], sign, p)[0]
        assert q.entry() == 0
        assert q.input_pN_nm == pytest.approx(sign * 462.5)
        assert q.imbalance_pN_nm == pytest.approx(0, abs=1e-9)
        assert q.lag == pytest.approx(pos, abs=1e-12)
        v[:, 4] += 0.006
        assert t.interpolate(lag, v[None], sign, p)[0].entry() == -961


def test_radius_and_force():
    lag, v, p = quadratic(1)
    panels = np.stack([v] * 7)
    panels[1, :, 1] = 8.01 / t.FORCE
    panels[2, :, 7] = 0.619
    panels[3, len(lag) // 2, 7] = 0.6
    panels[4, :, 0] = 20
    panels[5, :, 5] = 40
    panels[6, :, 5] = -t.torque(1) / t.TORQUE
    assert [q.entry() for q in t.interpolate(lag, panels, 1, p)] == [
        0,
        "support",
        "gap",
        "no seat",
        "no seat",
        "no bracket",
        "unstable",
    ]
    for pos, key in [(-0.305, "phase"), (0.305, "phase"), (-0.37, "endpoint"), (0.37, "endpoint")]:
        lag, v, p = quadratic(1, pos)
        assert t.interpolate(lag, v[None], 1, p)[0].entry() == key


def test_first_connected_minimum():
    lag, v, p = quadratic(-1)
    # A deeper, disconnected well must not attract the gear.
    v[20, 0] = -30
    v[100, 7] = 0.5
    q = t.interpolate(lag, v[None], -1, p)[0]
    assert q.entry() == 0
    v[100, 7] = 1
    assert t.interpolate(lag, v[None], -1, p)[0].entry() == "no bracket"


def test_guard_bad_fields():
    lag, v, p = quadratic(-1)
    for bad in (0, 1.1, True, None):
        with pytest.raises(ValueError):
            t.torque(bad)
    v[0, 1] = np.nan
    with pytest.raises(ValueError):
        t.interpolate(lag, v[None], -1, p)
    with pytest.raises(ValueError):
        t.bracket(lag[:-1], v[None, :-1], -1, p)


def test_local_sum():
    rng = np.random.default_rng(122)
    base = rng.normal(size=(8, 8))
    groups = {i: rng.normal(size=(4, 8, 8)) for i in [0, 1, 15]}
    choices = np.array([[0, 0, 2], [1, 3, 1], [3, 2, 1]])
    q = t.combine(base, groups, choices)
    for row, pattern in zip(q, choices, strict=True):
        pieces = [base, *[a[j] for a, j in zip(groups.values(), pattern, strict=True)]]
        np.testing.assert_array_equal(row[:, :6], sum(pieces)[:, :6])
        np.testing.assert_array_equal(row[:, 6:], np.min(pieces, axis=0)[:, 6:])
    for bad in [[[1, 0, 4]], [[2, 3, -1]], [[1, 3]], [[1.0, 2.0, 0.0]]]:
        with pytest.raises(ValueError):
            t.combine(base, groups, bad)


def test_factor():
    a = {
        "index": 0,
        "teeth": [15],
        "ticks": [[2, 3, "endpoint", -99], [3, 4, "no seat", "support"]],
    }
    assert t.factor(a).costs == ((0, 13), (0, 25), (2, 0), (1, 9801))
    a["ticks"][0][0] = False
    with pytest.raises(ValueError):
        t.factor(a)


def test_store(tmp_path):
    summary = tmp_path / "summary.json"
    terms = tmp_path / "measurements.json.gz"
    rows = [{"index": i, "teeth": [], "ticks": [[i], ["no seat"]]} for i in range(256)]
    t.record(summary, terms, rows, 1)
    assert t.restore(summary, terms) == rows
    with pytest.raises(ValueError):
        t.record(summary, terms, rows, 1)
    with pytest.raises(ValueError):
        t.summarize(rows[::-1])
    report = json.loads(summary.read_bytes())
    report["signs"].reverse()
    summary.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        t.restore(summary, terms)
    terms.write_bytes(b"junk")
    with pytest.raises(ValueError):
        t.restore(summary, terms)
