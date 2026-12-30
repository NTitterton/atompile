"""Check the observer using single synthetic traces, then repeat the saved experiment."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from atompile import torque_reading as t
from atompile.fetch import digest


def observation(y):
    return t.traces.Observation(t.TIMES, tuple(float(k) for k in y))


@pytest.mark.parametrize("period", t.PERIODS)
@pytest.mark.parametrize("velocity,load", [(0.0, -1.0), (40.0, -3.0), (-600.0, 1.0), (1.0, 80.0)])
def test_known(period, velocity, load):
    time = np.asarray(t.TIMES)
    phi = math.tau * time / period
    x = np.sin(phi)
    y = 1 - np.cos(phi)
    data = observation(velocity * x + load * y)
    beta = t.signal(data, f"fit-{period}")
    assert beta == pytest.approx(load, abs=1e-10)
    oracle = np.linalg.lstsq(np.column_stack((x, y)), data.angles_mdeg, rcond=None)[0]
    assert beta == pytest.approx(oracle[1], abs=1e-10)
    if velocity == -600.0 and period == 4000:
        assert t.predict(data) == 1 and t.predict(data, "tail") == -1


def test_quadratic():
    time = np.asarray(t.TIMES) / 1500.0
    x = observation(3 * time - 2 * time**2)
    assert t.signal(x, "quadratic") == pytest.approx(-2.0)
    signals = observation(np.concatenate((np.zeros(111), np.arange(40))))
    assert t.signal(signals, "tail") == 19.5
    assert t.signal(signals, "negative") == -1
    assert t.predict(observation(np.zeros(151))) == 0
    with pytest.raises(ValueError):
        t.basis(4200)
    with pytest.raises(ValueError):
        t.signal(x, "velocity")


def test_incomplete():
    for y in (np.ones(151), np.zeros(149), np.full(151, np.nan)):
        with pytest.raises(ValueError):
            t.predict(observation(y))
    with pytest.raises(ValueError):
        t.signal(t.traces.Observation((0, 10), (0.0, 1.0)))
    row = t.one({"positive": {"stop": {"reason": "early"}}}, {})
    assert all(v["correct"] == 0 and not v["both"] for v in row.values())


def test_matching():
    def choice(a, b):
        correct = int(a == 1) + int(b == -1)
        return dict(choice={"positive": a, "negative": b}, both=correct == 2, correct=correct)

    def record(first, second):
        return dict(scores={"tail": choice(*first), t.PRIMARY: choice(*second)})

    result = t.pair(
        [
            record((1, 1), (1, -1)),
            record((1, -1), (-1, 1)),
            record((-1, -1), (1, -1)),
            record((-1, 1), (-1, 1)),
        ],
        t.PRIMARY,
    )
    assert result == dict(
        starts=4,
        directions=8,
        correct=4,
        both=2,
        gains_both=2,
        losses_both=1,
        delta_both=1,
        gains_sign=2,
        losses_sign=2,
        delta_sign=0,
    )


def test_panel():
    path = Path("configs/torque-reading.json")
    assert digest(path) == t.RULES
    cfg = json.loads(Path("configs/warm-rim.json").read_bytes())
    plan = json.loads(Path("reports/warm-rim-plan.json").read_bytes())
    rows = [dict(**j, scores=t.one({}, cfg)) for j in plan["cases"]]
    group = t.summarize(cfg, plan, rows)
    assert group["primary"][t.PRIMARY]["starts"] == 24
    assert all(v[t.PRIMARY]["starts"] == 21 for v in group["without"].values())
    assert all(v[t.PRIMARY]["starts"] == 3 for v in group["controls"].values())
    for altered in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError):
            t.summarize(cfg, plan, altered)


def test_saved():
    path = Path("reports/torque-reading.json")
    if not path.exists():
        pytest.skip("Awaiting the complete thermal trial")
    data = json.loads(path.read_bytes())
    grade = Path("reports/warm-rim.json")
    assert data["thermal"] == digest(grade)
    cfg = json.loads(Path("configs/warm-rim.json").read_bytes())
    plan = json.loads(Path("reports/warm-rim-plan.json").read_bytes())
    ref = json.loads(grade.read_bytes())
    cases = t.origin.load_cases(Path("reports/warm-rim-samples.jsonl.gz"), ref["samples"])
    result = t.report((cfg, plan, cases), ref)
    for key in ("primary", "controls", "gears", "without"):
        assert data[key] == result[key]
    for x, y in zip(result["rows"], data["rows"], strict=True):
        for m in t.METHODS:
            a, b = (v["scores"][m] for v in (x, y))
            assert a["choice"] == b["choice"] and a["both"] == b["both"]
            for arm in t.DIRECTIONS:
                if a["signal"][arm] is not None:
                    assert b["signal"][arm] == pytest.approx(a["signal"][arm], abs=1e-9)
                else:
                    assert b["signal"][arm] is None
