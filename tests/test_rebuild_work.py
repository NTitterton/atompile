"""Pair individual starts by retained physical design and integration grid."""

import math
from pathlib import Path

import numpy as np
import pytest

from nanollm.rival.game import Installation
from nanollm.workshop import rebuild as r
from nanollm.workshop import rebuild_inputs as data
from nanollm.workshop import two_archive


@pytest.fixture
def work(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import rebuild_work

    return rebuild_work


def demo(stage):
    s = Installation(7, 0.0, 0.0, 0.5, -0.2, 0.1)
    options = r.menu(s)
    labels = [dict(passed=[1] * 8, work=0.4) for _ in range(7)]
    row = data.game_row(stage, 0, s, labels[0], labels)
    records = []
    spec = r.mode("opening" if stage == "screen" else stage)
    for i, b in enumerate(dict.fromkeys(options)):
        for d in ("speed", "torque"):
            for k, c in enumerate(s.trials()):
                if d == "speed":
                    n, dt = r.rows.speed_grid(c, spec)
                else:
                    t = c["pitch_ps"] * spec["pitches"]
                    n = 2 * math.ceil(0.5 * t / spec["dt"])
                    dt = t / n
                u = 1.0 + i
                info = dict(
                    status="completed",
                    steps=n,
                    requested_steps=n,
                    dt_ps=dt,
                    failed=[],
                    failures=[],
                    credit=0.8 if d == "speed" else 0.5,
                    ideal_work_ev=16.0 * u,
                    load_work_ev=8.0 * u,
                    positive_work_ev=9.0 * u,
                    delta_energy_ev=-u,
                    admissible=True,
                )
                records.append(two_archive.measurement(row["id"], i, d, k, b, c, spec, info))
    return {stage: [row]}, records


@pytest.mark.parametrize("stage", ["screen", "test", "refine", "endurance"])
def test_grid_and_duplicates(work, stage):
    panels, raw = demo(stage)
    assert work.GRID[stage] == tuple(r.settings()["panels"][stage][k] for k in ("pitches", "dt"))
    measurements = work.recover(panels, reversed(raw))
    assert len(measurements) == 6
    ok, brake, supply = work.select(panels[stage], np.array([[1], [2], [3]]), measurements, "speed")
    assert ok.shape == (1, 3, 4) and ok.all()
    assert brake[0, :, 0].tolist() == [16, 16, 24]
    assert supply[0, :, 0].tolist() == [20, 20, 30]


@pytest.mark.parametrize(
    "field",
    [
        "clock",
        "credit",
        "pitches",
        "requested_steps",
        "steps",
        "status",
        "dt_ps",
        "admissible",
        "failures",
        "id",
        "driver_start",
        "load_work_ev",
    ],
)
def test_bad_launch(work, field):
    panels, raw = demo("test")
    raw[14][field] = {
        "clock": 99,
        "credit": 0.7,
        "pitches": 48,
        "requested_steps": 1,
        "steps": 2,
        "status": "unseated",
        "dt_ps": 0.1,
        "admissible": False,
        "failures": ["timeout"],
        "id": "bad",
        "driver_start": 6,
        "load_work_ev": 65.0,
    }[field]
    with pytest.raises(ValueError):
        work.recover(panels, raw)


def test_energy_denominators(work):
    # Both pass three starts. The 3,000 eV failure is excluded from totals.
    ok = np.array([[[1, 1]], [[1, 0]]], bool)
    a = (ok, np.array([[[2.0, 3.0]], [[3.0, 3000.0]]]), np.array([[[3.0, 4.0]], [[5.0, 4000.0]]]))
    b = (np.ones_like(ok), np.full(ok.shape, 1.0), np.full(ok.shape, 2.0))
    draws = np.array([[0, 0], [1, 0], [1, 1]])
    m = work.shared(a, b, work.weights(draws))
    assert m["slots"] == 4 and m["common"] == 3
    assert m["left_passes"] == [3] and m["right_passes"] == [4]
    e = m["energy"]
    assert e["left"] == dict(brake_ev=8.0, supply_ev=12.0, fraction=8 / 12)
    assert e["right"] == dict(brake_ev=3.0, supply_ev=6.0, fraction=0.5)
    assert e["brake_per_start_ev"]["mean"] == pytest.approx(5 / 3)
    assert e["supply_per_start_ev"]["mean"] == 2.0
    assert e["fraction"]["mean"] == pytest.approx(1 / 6)
    assert e["fraction"]["interval"] == pytest.approx(
        np.percentile([5 / 7 - 0.5, 8 / 12 - 0.5, 3 / 5 - 0.5], [5, 95])
    )
    assert e["fraction"]["interval"] == pytest.approx(
        work.shim_work.shared(a, b, draws)["energy"]["interval"]
    )
    ok[0] = False
    assert work.shared(a, b, work.weights(draws))["energy"]["empty"] == 1
    ok[:] = False
    assert work.shared(a, b, work.weights(draws))["energy"] is None
