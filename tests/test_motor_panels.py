"""Hold out complete installations and count identical physical machines only once."""

import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from test_motor_league import completed

from nanollm.rival import game
from nanollm.workshop import motor_game as g
from nanollm.workshop import motor_panels as panels


def test_reserved_installations():
    arms = [panels.conditions(name) for name in ("validation", "test", "live")]
    assert [len(v) for v in arms] == [24, 192, 96]
    assert len(set(sum(arms, []))) == 312
    assert panels.conditions("refine") == arms[1][:24]
    assert panels.conditions("endurance") == arms[1][:32]
    with pytest.raises(ValueError):
        panels.conditions("probe")


def test_conserve_duplicate_positions():
    a, b = game.openings()[:2]
    repeated = panels.unique(dict(left=[a, b, a], right=[b]))
    assert repeated == dict(builds=[a.program, b.program], groups=dict(left=[0, 1, 0], right=[1]))
    with pytest.raises(ValueError):
        panels.unique(dict(left=[]))
    with pytest.raises(ValueError):
        panels.schedule("validation", [], {})


def trial(ok=True):
    return completed(
        positive_work_ev=1.0,
        delta_energy_ev=0.0,
        ideal_work_ev=1.0,
        load_work_ev=0.9,
        credit=0.9 if ok else 0.0,
        admissible=ok,
        failures=[] if ok else ["support"],
        peak_reaction_nn=7.0 if ok else 10.0,
    )


def test_selection_preserves_first_tie_and_duplicate_candidates():
    options = game.openings()
    groups = {k: options[:2] for k in g.settings()["selection"]["groups"]}
    groups["motor"] = [options[1], options[0], options[1]]
    plan = panels.schedule("validation", [groups] * 24, {"origin": "test"})
    scores = [[[trial()] * 4, [trial()] * 4] for _ in range(24)]
    stamp = dict(plan=panels.fingerprint(plan))
    book = panels.select(plan, stamp, scores)
    assert book["winners"]["speed"] == options[0].program
    assert book["winners"]["motor"] == options[1].program
    assert book["scores"]["motor"] == [0.9] * 3
    with pytest.raises(ValueError):
        panels.select(plan, stamp, scores[1:])
    with pytest.raises(ValueError):
        panels.select(plan, dict(plan="fake"), scores)
    queries = copy.deepcopy(scores)
    queries[0][0][1] = trial(False)
    selection = panels.select(plan, stamp, queries)
    assert selection["winners"]["motor"] == options[0].program


def test_comparison_keeps_all_four_starts_together():
    a, b = game.openings()[:2]
    groups = dict(motor=[a], speed=[b])
    plan = panels.schedule("refine", [groups] * 24, "fixed")
    stamp = dict(plan=panels.fingerprint(plan))
    outcomes = [[[trial()] * 4, [trial()] * 3 + [trial(False)]]] * 24
    draws = np.random.default_rng(88).integers(0, 24, size=(90, 24))
    summary, raw = panels.compare(plan, stamp, outcomes, draws)
    assert summary["arms"]["motor"]["complete"] == 24
    assert summary["arms"]["speed"]["by_start"]["cold-"] == 0
    result = summary["paired"]["motor-speed"]
    assert result["common"]["starts"] == 72
    assert result["complete"]["delta"] == 1.0
    assert result["score"]["delta"] == pytest.approx(0.9 * (1 - 3 / 8))
    assert raw["motor"]["pass_rate"].shape == (24, 4)
    assert result["score"]["interval"] == pytest.approx([result["score"]["delta"]] * 2)
    with pytest.raises(ValueError):
        panels.compare(plan, stamp, outcomes, draws[:, 1:])


def test_partial_run_then_replay(tmp_path, monkeypatch):
    def fake(b, c, spec):
        return dict(motion=[1], result=trial())

    monkeypatch.setattr(g.motor, "launch", fake)
    monkeypatch.setattr(g.motor, "check", lambda *args, **kwargs: None)
    b = game.openings()[0]
    groups = dict(motor=[b], speed=[b])
    plan = panels.schedule("refine", [groups] * 24, "fixed")
    with ThreadPoolExecutor(1) as pool:
        assert panels.collect(tmp_path, plan, pool=pool, stop=2, reserve=1) is None
        with pytest.raises(ValueError, match="Missing"):
            panels.collect(tmp_path, plan)
        stamp, rows = panels.collect(tmp_path, plan, pool=pool, reserve=1)
    assert stamp["launches"] == 96 and stamp["samples"] == 96
    assert panels.collect(tmp_path, plan) == (stamp, rows)
    with pytest.raises(ValueError, match="Wrong machine"):
        panels.collect(tmp_path, dict(plan, source="other"))
    with pytest.raises(ValueError, match="published"):
        panels.locked(tmp_path, None)
