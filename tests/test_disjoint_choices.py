"""Use invented returns to check masking, search budgets and the seven-way reference."""

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import disjoint as dj
from nanollm.gears import probe_game as pg
from nanollm.gears import probe_picker as cpu
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_metrics as tm


@pytest.fixture
def results(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("disjoint_results")


def game():
    rows = dj.exam.questions()
    y = np.ones((len(rows), 75, 4))
    flags = np.array([r["cohort"] == "reserved" for r in rows])
    allowed = dj.mask(dj.questions())
    partial = y[flags]
    partial[allowed] = 0
    partial[np.arange(len(partial)), allowed.argmax(-1)] = 0.7
    y[flags] = partial
    return dj.subset(ta.Game(tuple(rows), y, y > 0), dj.questions())


def test_restricted_uniform_oracle_and_comparison():
    data = game()
    n = len(data)
    allowed = dj.mask(data.questions)
    i, j = np.where(allowed)
    first, second = j[::7], j[1::7]
    cfg = dict(draws=64, seed=31, percentiles=[5, 95])
    result = dj.compare(data, first, second, interval=cfg)["reserved"]
    top = result["attainable"]
    assert top["actions"] == 7
    assert top["uniform"]["delivery"] == pytest.approx(0.1)
    assert top["uniform"]["expected_perfect"] == n / 7
    assert top["uniform"]["expected_passes"] == 4 * n / 7
    assert top["oracle"]["delivery"] == pytest.approx(0.7)
    assert result["difference"]["delivery"]["interval"] == pytest.approx([0.7, 0.7])
    assert result["matches"]["wins"] == n
    assert result["candidate"]["perfect"] == n
    assert result["opponent"]["perfect"] == 0
    assert tm.baseline(data)["oracle"]["delivery"] == 1
    with pytest.raises(ValueError):
        dj.compare(data, first, (~allowed).argmax(-1), interval=cfg)
    allowed[i[0], j[0]] = False
    with pytest.raises(ValueError):
        tm.baseline(data, allowed=allowed)


@pytest.mark.parametrize("mode", pg.MODES)
def test_masked_probe_is_blind_to_unmeasured_moves(results, mode):
    rows = dj.questions()[:5]
    rng = np.random.default_rng(62)
    h = rng.integers(-3, 4, (len(rows), ta.WIDTH)).astype(np.float32)
    y = rng.random((len(rows), ta.N, pg.TRIALS))
    short = dict(delivery=y, passed=y > 0, league=rng.uniform(-1, 1, (len(rows), ta.N)))
    data = pg.Inputs.make(rows, short, h)
    weights = {
        k: rng.normal(0, 0.1, (3, *shape)).astype(np.float32)
        for k, shape in cpu.shapes(mode).items()
    }
    if mode == "joint":
        weights["center"][:] = 0
        weights["rms"][:] = 1
    agent = cpu.Searcher(mode, weights)
    choose = results.choices.simulate
    allowed = dj.mask(rows)
    for fixed in (False, True):
        full = choose(agent, data, np.ones_like(allowed), fixed)
        check = agent.search(data, fixed=fixed)
        assert np.array_equal(full[:, :5], check.attempts)
        assert np.array_equal(full[:, -1], check.submitted)
        sequence = choose(agent, data, allowed, fixed)
        for choices, flags in zip(sequence, allowed, strict=True):
            assert len(set(choices)) == 5
            assert choices[-1] in choices[:-1]
            assert flags[choices].all()
        poison = np.full_like(data.signals, np.nan)
        idx = np.arange(len(rows))[:, None], sequence[:, :5]
        poison[idx] = data.signals[idx]
        assert np.array_equal(
            choose(agent, replace(data, signals=poison), allowed, fixed), sequence
        )
        with pytest.raises(ValueError):
            choose(agent, data, np.zeros_like(allowed), fixed)


def test_scoring_history_and_plan(results):
    panel = dj.questions()
    cfg = results.choices.design.settings()
    cfg["bootstrap"]["draws"] = 32
    single, search = results.choices.names(cfg)
    record = dict(
        ids=[q["id"] for q in panel],
        plan=results.choices.design.PIN,
        menu=dj.PIN,
        short_only=False,
        single={k: [q["codes"][0] for q in panel] for k in single},
        search={k: [q["codes"][:5] + [q["codes"][1]] for q in panel] for k in search},
    )
    answers = results.choices.validate(panel, cfg, record)
    assert (len(single), len(search)) == (13, 12)
    tab = results.score(game(), answers, record, cfg)
    assert tab["settings"] == 9408
    for item in tab["search"].values():
        assert item["possible"] == 336
        assert item["missed_delivery"]["requests"] == pytest.approx(0.7)
    for item in tab["primary"].values():
        assert item["delivery"]["interval"] == [0.0, 0.0]
    record["search"][search[0]][0][-1] = panel[0]["codes"][6]
    with pytest.raises(ValueError, match="unmeasured"):
        results.choices.validate(panel, cfg, record)
