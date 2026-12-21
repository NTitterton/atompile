"""Paired delivery gains must be attributable even when a request has no feasible action."""

import json

import numpy as np
import pytest

from atompile.tasks import fingerprint
from nanollm.gears import turn_metrics as tm


def problem():
    rows = tuple(
        dict(
            id=fingerprint(str(i)),
            prompt=str(i),
            mesh="P6-P6",
            details=json.dumps(dict(mesh="P6-P6", pitch=18, load=360 if i == 0 else 810)),
        )
        for i in range(4)
    )
    d = np.zeros((4, 75, 4))
    d[0, 0] = [0.5, 0.5, 0.5, 0.5]
    d[0, 1] = [0.7, 0.7, 0.7, 0]
    d[1, 0] = 0.9
    d[1, 1] = 0.1
    d[2, 0] = [0, 0, 0.4, 0.4]
    d[2, 1] = [0, 0.1, 0.3, 0.3]
    return tm.ta.Game(rows, d, d != 0)


def test_pair_decomposition_and_sensitivity():
    g = problem()
    x = np.zeros(4, dtype=int)
    y = np.ones(4, dtype=int)
    energy = np.where(g.passed, 5 * g.delivery, np.nan)
    c = dict(seed=21, draws=1000, percentiles=[5, 95])
    p = tm.Panel.create(g, c, work=dict(ev=energy))
    a, b = p.summary(x), p.summary(y)
    assert a["pass_distribution"] == [1, 0, 1, 0, 2] and b["perfect"] == 1
    assert a["delivery"]["requests"] == pytest.approx(0.4)
    assert a["delivery"]["cells"] == pytest.approx((0.5 + 1.1 / 3) / 2)
    assert np.all(p.draws[:, 0] == 0) and np.all(p.draws[:, 1:] > 0)
    r = p.compare(x, y)
    assert r["cases"]["common"] == 9 and r["cases"]["gained"] == 1 and r["cases"]["lost"] == 1
    assert r["perfect"]["delta"] == 1
    assert r["cases"]["ev"]["delta"] == pytest.approx(r["cases"]["delivery"]["delta"] * 5)
    assert sum(r["contributions"].values()) == pytest.approx(
        a["delivery"]["requests"] - b["delivery"]["requests"]
    )
    assert np.allclose(
        p.compare(y, x)["delivery"]["interval"], -np.array(r["delivery"]["interval"][::-1])
    )
    assert p.compare(x, x)["delivery"]["interval"] == [0.0, 0.0]
    assert p.compare(x, x + 2)["cases"]["ev"]["left"] is None
    with pytest.raises(ValueError):
        p.summary(-y)
    with pytest.raises(ValueError):
        tm.Panel.create(g, c, work={"x": np.zeros((1, 2))})


def test_hindsight_bounds_and_action_ids():
    g = problem()
    s = tm.baseline(g)
    assert s["none"] == 1 and s["possible"] == 2
    assert (
        s["oracle"]["perfect"] == 1 and s["oracle"]["delivery"] > s["pass_first_oracle"]["delivery"]
    )
    assert s["uniform"]["expected_perfect"] == pytest.approx(3 / 75)
    seq = {q["id"]: f"00{i % 3}" for i, q in enumerate(g.questions)}
    assert np.array_equal(tm.picks(g.questions, dict(reversed(seq.items()))), [0, 1, 2, 0])
    seq.pop(g.questions[-1]["id"])
    with pytest.raises(ValueError):
        tm.picks(g.questions, seq)


def test_motion_accounting_and_mesh_breakdowns(monkeypatch):
    import importlib
    from pathlib import Path

    import pyarrow as pa

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    r = importlib.import_module("turn_results")
    prompt = "test prompt"
    rows = [
        dict(
            id=fingerprint(prompt),
            prompt=prompt,
            mesh="M",
            details=json.dumps(dict(mesh="M", load=360, pitch=18, support=8)),
        )
    ]
    values = [
        dict(
            status="completed",
            ratio_fraction=1.0,
            peak_phase_teeth=0.12,
            energy_error_fraction=0.000001,
            delivery_fraction=0.91,
            min_r_over_sigma=0.71,
            peak_reaction_nn=4.0,
        ),
        dict(status="collision"),
        dict(status="unseated"),
    ]
    values.append(dict(values[0], peak_reaction_nn=8.2, min_r_over_sigma=0.60))
    t = pa.Table.from_pylist(values)
    ix = np.tile(np.arange(4), (1, 75, 1))
    data = dict(delivery=np.where(ix == 0, 0.91, 0), passed=(ix == 0), motion=ix)
    failure = r.assess_failures(rows, data, t)
    assert set(failure) == {
        "collision",
        "unseated",
        "support",
        "clearance",
        "balance",
        "ratio",
        "phase",
    }
    assert np.array_equal(failure["support"], failure["clearance"])
    arm = dict(one=np.zeros(1, dtype=int), two=np.ones(1, dtype=int))
    panel = r.panel_scores(
        rows,
        data,
        np.arange(1),
        arm,
        [["one", "two"]],
        {},
        dict(draws=4, seed=16, percentiles=[5, 95]),
        reasons=failure,
    )
    assert panel["baselines"]["possible"] == 0
    assert panel["paired"][0]["cases"]["common"] == 1
    assert panel["by_mesh"]["M"]["policies"]["one"]["failures"]["support"] == 1
    assert panel["by_mesh"]["M"]["policies"]["two"]["passes"] == 1
    data["passed"][0, 0, 1] = True
    with pytest.raises(ValueError):
        r.assess_failures(rows, data, t)
