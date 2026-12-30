"""Regression checks for path order, cumulative drift and stopped continuations."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import load_sequences as g


def test_schedule():
    a, b = (g.schedule(mode) for mode in g.MODES)
    assert len(set(a)) == len(a) == 24 and b == a[::-1]
    assert a[0] == ("high", "04-") and a[-1] == ("low", "37+")
    assert [g.torque(*x) for x in a] == [n * s for n in (1265, 1070, 875) for s in [-1, 1] * 4]
    with pytest.raises(ValueError):
        g.schedule("third")
    with pytest.raises(ValueError):
        g.torque("low", "04")


def test_drift_from_distinct_origins():
    z = np.asarray([6, 1])
    a = np.zeros((2, 6))
    b = a.copy()
    b[1, 2] = 0.008
    c = b + b
    one = g.movement(z, a, b)
    two = g.movement(z, b, c)
    full = g.movement(z, a, c)
    assert one == two and g.maximum(full) == 0.016
    first = dict(energy_eV=0.0)
    pulse = {"release": {"record": {"energy_eV": 1e-5}}}
    assert g.cumulative(first, pulse, two)["within"]
    assert not g.cumulative(first, pulse, full)["within"]
    pulse["release"]["record"]["energy_eV"] = -1.0001e-5
    assert not g.cumulative(first, pulse, two)["within"]
    pulse["release"] = None
    assert g.cumulative(first, pulse, None) is None
    with pytest.raises(ValueError):
        g.cumulative(first, pulse, two)
    full["H"]["shifted"][1] = 0
    with pytest.raises(ValueError):
        g.maximum(full)


def test_missed_return_kept_after_local_recovery():
    ref = {key: dict(passed=True) for key in g.schedule("ascending")}
    points = [
        dict(
            level=lev,
            axis=key,
            attempted=True,
            resolved=True,
            returned=True,
            local=True,
            cumulative=dict(within=True, max_A=0.0001, change_eV=0.0),
            passed=True,
            return_A=0.0001,
        )
        for lev, key in ref
    ]
    points[5]["passed"] = False
    points[5]["cumulative"] = dict(within=False, max_A=0.03, change_eV=-0.02)
    v = g.summarize(points, ref)
    assert v["local"] == 24 and v["passed"] == 23 and not v["full"]
    assert v["max_path_A"] == 0.03 and v["max_step_A"] == 0.0001 and v["max_path_eV"] == 0.02
    assert v["first_miss"]["step"] == 6 and v["last"]["within"]
    assert v["lost"] == [list(g.schedule("ascending")[5])]
    points[11]["resolved"] = False
    with pytest.raises(ValueError):
        g.summarize(points, ref)
    for j, v in enumerate(points[11:]):
        v.update(
            attempted=not j,
            resolved=False,
            local=False,
            passed=False,
            cumulative=None,
            return_A=None,
            returned=False,
        )
    v = g.summarize(points, ref)
    assert (
        v["resolved"] == 11 and v["attempted"] == 12 and v["passed"] == 10 and len(v["lost"]) == 14
    )
    bad = deepcopy(points)
    bad[11] = bad[12]
    with pytest.raises(ValueError):
        g.summarize(bad, ref)


def test_wrong_start_rejected_before_loading():
    ref = dict(state_sha256="1" * 64)
    fake = {"level": "high", "axis": "04-", "from": "0" * 64}
    with pytest.raises(ValueError, match="order"):
        g.classify(ref, ref, fake, "high", "04-", {}, {})
    fake["from"] = ref["state_sha256"]
    with pytest.raises(ValueError, match="order"):
        g.classify(ref, ref, fake, "high", "15-", {}, {})
