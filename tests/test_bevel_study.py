"""No test information is needed to select the right-angle transmission."""

import copy
import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nanollm.bevel import shafts, study


@pytest.fixture
def game(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("bevel_play")


def test_protocol():
    cfg = study.settings()
    rows = study.designs(cfg)
    x = list(study.jobs(cfg, "training"))
    assert len(set(rows)) == 2592 and len(x) == 972 and len(x[0].indices) == 32
    assert x[0].trial.load == -x[1].trial.load
    assert x[0].setup == x[1].setup
    assert len({k for j in x for k in j.indices}) == 2592
    assert len(list(study.jobs(cfg, "diagnostic"))) == 16
    train = study.conditions(cfg, "training")
    v = study.conditions(cfg, "validation")
    t = study.conditions(cfg, "testing")
    assert len({tuple(r) for r in train + v + t}) == 50
    assert study.conditions(cfg, "duration") == study.conditions(cfg, "cold") == t[:8]
    assert study.conditions(cfg, "refinement") == t[:8]
    with pytest.raises(ValueError):
        list(study.jobs(cfg, "testing"))
    with pytest.raises(ValueError):
        list(study.jobs(cfg, "validation", {"stage": "testing", "protocol": study.PIN}))


def test_simultaneous_play_and_known_payoff(game):
    pay = np.array([[0.5, 1], [0, 0.75]])
    a, b, curve = game.solve(pay, 256, 0.5)
    assert a[0] > 0.95 and b[0] > 0.95
    assert curve[-1]["lower"] <= 0.5 <= curve[-1]["upper"] and curve[-1]["gap"] < 0.05
    p, q, c = game.solve(np.eye(3), 42, 0.5)
    np.testing.assert_allclose(p, q)
    assert c[-1]["round"] == 42 and c[-1]["gap"] < 1.0e-12
    with pytest.raises(ValueError):
        game.solve(-pay, 1, 0.5)
    pairs, m = game.prior_matrix(study.settings(), 6)
    assert len(pairs) == 15 and m.shape == (15, 6)
    np.testing.assert_allclose(m.sum(1), 1.0)
    y = np.array([1, 0.5, 0.1, 0.2, 0.25, 0.15])
    assert min(m @ y) == pytest.approx(0.5 * y.mean() + 0.5 * (0.1 + 0.15) / 2)


def test_symmetric_launch_utility_and_tie_breaks(game):
    rows = [
        dict(index=i, case=k, trial={"load": s * 810}, credit=z)
        for i, z in [(4, 0.8), (1, 0.4)]
        for k in range(12)
        for s in (-1, 1)
    ]
    indices, table = game.panel(rows)
    assert indices == [1, 4] and table.shape == (2, 12)
    assert game.select(indices, table, dict(shortlist=indices, mean=1))["winner"] == 4
    assert game.select(indices, table * 0, dict(shortlist=indices, mean=4))["winner"] == 1
    with pytest.raises(ValueError):
        game.panel(rows + rows[:1])
    with pytest.raises(ValueError):
        game.panel(rows[:-1])
    with pytest.raises(ValueError):
        game.fit(study.settings(), "testing", rows, {})


def test_selection_from_small_fixture(game):
    cfg = study.settings()
    cfg["play"]["rounds"] = 12
    cfg["grid"]["outward_angstrom"] = [1.375]
    cfg["grid"]["input_count"] = 2
    indices = list(range(len(study.designs(cfg))))
    x = np.full((len(indices), 6), 0.2)
    x[1] = 0.75
    x[4, :5] = 1
    x[4, -1] = 0
    doc = game.shortlist(cfg, indices, x)
    assert doc["mean"] == 4 and doc["pure"] == 1
    assert {1, 4, doc["reference"]} <= set(doc["shortlist"]) and len(doc["shortlist"]) <= 7
    chosen = dict(stage="validation", protocol=study.PIN, winner=3, mean=4)
    labels = study.choices(cfg, "testing", chosen)
    assert labels["zero_input"] == 2 and labels["selected"] == 3 and labels["mean"] == 4
    tests = list(study.jobs(cfg, "testing", chosen))
    assert len(tests) == len(set(labels.values())) * 32 * 4
    assert all(j.trial.cold for j in study.jobs(cfg, "cold", chosen))


def test_job_reuse_and_detection(tmp_path, game):
    cfg = study.settings()
    case = next(study.jobs(cfg, "training"))
    j = replace(case, trial=replace(case.trial, pitches=1, dt=0.02))
    source = study.simulate(j, cfg, shafts.load())
    pin = study.reviewed(j, source, cfg)
    path = tmp_path / "fixture.json.gz"
    game.sim.put(path, dict(context="a", launch=j.contract(), answers=pin, rows=source))
    assert game.sim.get(path, j, "a", cfg) == source
    with pytest.raises(ValueError):
        game.sim.get(path, j, "b", cfg)
    for key in ("index", "credit", "change_ev", "phase_teeth"):
        changed = copy.deepcopy(source)
        changed[5][key] += 1
        with pytest.raises(ValueError):
            study.reviewed(j, changed, cfg)
    with pytest.raises(ValueError):
        study.reviewed(j, source[:-1], cfg)
