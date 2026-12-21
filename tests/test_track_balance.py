"""Separate interpolated self-play from selection and fresh direct drive tests."""

from dataclasses import asdict

import numpy as np
import pytest

from nanollm.gears import balance as game
from nanollm.gears import balance_trials as study
from nanollm.gears import response as field


def test_policy_gradient_matches_mixed_log_likelihood():
    values = np.array([0.3, -0.2, 1.1, -0.4])
    moves = np.array([2, 0, 0, 3, 2, 2, 2, 0])
    weights = np.linspace(-0.7, 0.83, len(moves))
    mixing = 0.16

    def score(x):
        p = (1 - mixing) * game.softmax(x) + mixing / len(x)
        return np.mean(np.log(p[moves]) * weights)

    actual = game.gradient(moves, weights, game.softmax(values), mixing)
    h = 1e-5
    expected = [
        (score(values + h * d) - score(values - h * d)) / (2 * h) for d in np.eye(len(values))
    ]
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


def test_frozen_policy_gets_same_draws_and_conditions():
    cfg = field.read(game.PLAN)
    cfg["search"].update(rounds=5, duels=4, shortlist=8, crossover=4, finalists=2)

    class Model:
        def screen(self, p, t, substeps):
            return dict(
                status="completed",
                delivery_fraction=(p.upper_axial + 8) / 16,
                peak_reaction_nn=4,
                min_r_over_sigma=0.8,
                ratio_fraction=1,
                peak_phase_teeth=0,
                energy_error_fraction=0.0001,
            )

    league = game.training(cfg, 25, "league", Model())
    fixed = game.training(cfg, 25, "uniform", Model())
    assert league["history"][0] == fixed["history"][0]
    assert league["final_policy"] != fixed["final_policy"]
    for j, (a, b) in enumerate(zip(league["history"], fixed["history"], strict=True)):
        for v, w in zip(a, b, strict=True):
            assert v["opponent"] == w["opponent"] <= j
            assert v["case"] == w["case"]
    scores = game.rank(cfg, league, Model())
    assert scores["cases"] == game.rank(cfg, fixed, Model())["cases"]
    assert len(set(map(tuple, scores["finalists"]))) == 2
    assert scores == game.rank(cfg, game.training(cfg, 25, "league", Model()), Model())


def test_schedules_pair_both_shaft_orders_and_both_signs():
    cfg = field.read(game.PLAN)
    cases = study.schedule(cfg, "test")
    assert len(cases) == 72
    warm = [r for r in cases if r["mode"] == "warm"]
    assert len(warm) == 48
    for case in cases:
        assert case == dict(warm[case["index"]], mode=case["mode"])
        a, b, c, d = game.trials(case, cfg)
        assert a.swap() == b and c.swap() == d and c.load == -a.load
        assert len({t.reference_work for t in (a, b, c, d)}) == 1
        assert (a.dt == 0.01) == (case["mode"] == "half")
        assert a.cold == (case["mode"] == "rest")
    others = [r for stage in ("selection", "qualification") for r in study.schedule(cfg, stage)]
    assert not {r["pitch"] for r in others} & {r["pitch"] for r in cases}


def test_portable_direct_results_and_all_four_accounting(tmp_path):
    cfg = field.read(game.PLAN)
    cfg["search"].update(seeds=[2], finalists=2)
    cfg["test"].update(draws=32, loads=[375], pitch=[53], per_cell=2, repeats=1)
    content = dict(
        settings=cfg,
        source="fixture",
        calibration={},
        search={
            k + "-2": dict(finalists=[[2, 3, 1, 1, 2], [1, 4, 5, 3, 3]])
            for k in ("league", "uniform")
        },
    )
    empty = dict(
        status="unseated",
        reason="No initial collision-free mesh",
        steps=0,
        admissible=False,
        accurate=False,
        utility=-1.0,
    )
    previous = content["search"]
    for stage in study.STAGES:
        programs = study.layouts(cfg, stage, previous)
        cases = study.schedule(cfg, stage)
        content[stage] = {
            name: [[empty.copy() for _ in range(4)] for c in cases] for name in programs
        }
        if stage != "test":
            previous = study.select(cfg, stage, programs, cases, content[stage])
    report = study.reproduce(content)
    assert report["test"]["results"]["league"]["warm"]["all_four"] == 0
    assert report["test"]["programs"]["original"] == asdict(field.BASE)
    path = tmp_path / "archive.gz"
    study.archive(path, content, report)
    assert study.restore(path, report) == content
    content["selection"]["league-2-0"][0][1]["utility"] = 0.9
    with pytest.raises(ValueError):
        study.reproduce(content)
    item = dict(passes=[1, 1, 1, 0], credit=[0.1, 0.2, 0.3, 0.0], utility=[0.1, 0.3, 0.2, -1.0])
    assert study.performance([item, dict(item, passes=[1] * 4)])["all_four"] == 1


def test_complete_step_panel_preserves_errors_and_all_original_repeats(monkeypatch):
    import importlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    extended = importlib.import_module("track_stability")
    cfg = field.read(game.PLAN)
    base, stored = extended.grid(cfg)
    assert len(base) == 48 and len(stored) == 72
    known = set(stored)
    for mode, settings, items in extended.extra(cfg):
        assert len(items) == (48 if mode == "rest_half" else 36)
        for c in items:
            i = c["index"]
            assert (mode, i) not in known
            known.add((mode, i))
            assert dict(c, mode="warm") == base[i]
            spec = list(game.trials(c, settings))
            assert len(spec) == 4 and len({t.reference_work for t in spec}) == 1
            for t in spec:
                assert t.dt == (0.01 if mode.endswith("half") else 0.02)
                assert t.cold == mode.startswith("rest")
    assert known == {(m, i) for m in extended.MODES for i in range(48)}
