"""Test the paired label definition, observations and rejected trials."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from atompile import indexed_motion as s
from atompile.fetch import digest


def panel():
    # The output is at speed. A small nonzero net power drives the brake.
    v = np.zeros((s.N, len(s.COLUMNS)))
    v[:, [0, 2, 3, 4, 6, 8, 10, 12, 13, 14]] = 1.0
    v[:, 11] = 925
    return v


def test_fallbacks_and_motor_thresholds():
    x = panel()
    assert s.admitted(x).all()
    x[1, 4] = x[5, 4] = 0.899
    x[6, 3] = 0.75
    x[8, 6] = 0.679
    x[9, 7] = 8.01
    x[10] = 0
    assert np.flatnonzero(~s.admitted(x)).tolist() == [5, 6, 8, 9, 10]
    x[23, 8] = 4
    with pytest.raises(ValueError):
        s.validate(x)
    assert s.start(0) == (0, "speed", "moving_forward")
    assert s.start(127) == (15, "torque", "cold_reverse")
    assert s.start(7) == (0, "torque", "cold_reverse")
    for i in [128, True, -1]:
        with pytest.raises(ValueError):
            s.start(i)


def test_impossible_and_mismatched():
    with pytest.raises(ValueError):
        s.validate(panel()[:1])
    with pytest.raises(ValueError):
        s.confusion(np.ones(7), np.ones(7))
    with pytest.raises(ValueError):
        s.errors(np.zeros((3, 4)), np.zeros((2, 4)))
    assert s.errors(np.array([]), np.array([])) is None
    x = panel()
    x[0, 0] = 3
    with pytest.raises(ValueError):
        s.validate(x)
    x = panel()
    x[0, 11] = -10
    with pytest.raises(ValueError):
        s.admitted(x)


def test_compare_prior():
    v = panel()[None, :, :]
    estimated = v.copy()
    estimated[0, 0, 2] = 0.87
    ok = {k: np.ones((1, s.N), bool) for k in s.old.PANELS}
    ok["5fs"][0, 5] = False
    row = dict(late=1.0, throughput=1.0, **{k: v[0, 0, i] for k, i in s.SIGNALS.items()})
    actual = {panel: [[row] * s.N] for panel in s.old.PANELS}
    q = s.compare(estimated, (ok, actual), ["gear"])
    assert q["speed"]["false_reject"] == q["torque"]["false_pass"] == 1
    assert q["both"]["measured"] == 127 and q["both"]["both"] == 126
    assert q["both"]["by_step"]["1.25fs"]["false_pass"] == 0
    assert q["speed"]["by_step"]["5fs"]["errors"]["ratio"]["maximum"] == pytest.approx(0.13)
    assert q["torque"]["by_step"]["5fs"]["errors"]["late"]["mean_absolute"] == 0


def test_official_results():
    pilot = Path("reports/indexed-motion-pilot.json")
    if not pilot.exists():
        pytest.skip("Awaiting pilot")
    summary = json.loads(pilot.read_bytes())
    raw = pilot.with_name("indexed-motion-pilot.json.gz")
    assert summary["tape"] == digest(raw)
    with gzip.open(raw, "rb") as stream:
        data = json.load(stream)
    assert set(data) == set(s.SETTINGS)
    for k, v in data.items():
        assert (
            np.sum(s.labels(np.asarray(v))) == summary["results"]["grids"][k]["both"]["estimated"]
        )
