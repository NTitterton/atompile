import itertools
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain.arena import Payoffs
from nanollm.search.audit import Panel, chance, score_moves


@pytest.mark.parametrize("first", [None, 0, 1, 2, 4])
def test_exact_query_budget_controls(first):
    u = [0.5, 0.5, -0.1, 0.9, 0.5]
    ok = [True, False, True, False, True]
    truth = [
        score_moves(u, ok, list(p))
        for p in itertools.permutations(range(5))
        if first is None or p[0] == first
    ]
    expected = chance(u, ok, 5, first)
    for name in ("utility", "visited", "returned"):
        assert np.allclose(
            getattr(expected, name), np.mean([getattr(t, name) for t in truth], axis=0)
        )
    with pytest.raises(ValueError, match="repeated"):
        score_moves(u, ok, [1, 2, 1])


def test_visit_is_not_always_return_and_weights():
    actions = ("a", "b", "c", "d", "e")
    rows = []
    games = []
    for i in range(4):
        y = np.zeros((5, 2), dtype=bool)
        if i == 0:
            y[1] = True
        g = Payoffs(
            actions, np.repeat(np.array([0.1, -0.1, 0.2, 0.05, -0.90])[:, None], 2, axis=1), y, 0, 0
        )
        games.append(g)
        rows.append(SimpleNamespace(actions=actions, answer=g.teacher, group=str(i), task="gear"))
    pool = SimpleNamespace(rows=rows, weight=torch.tensor([3.0, 1.0, 1.0, 1.0]))
    panel = Panel(pool, games)
    policy = panel.policy([[1, 0, 2, 3, 4]] * 4, detail=True)
    assert policy["solvable"] == pytest.approx(0.5)
    assert np.allclose(policy["utility"], [-0.1, 0.1, 0.2, 0.2, 0.2])
    assert np.allclose(policy["visited"], [0.5] * 5)
    assert np.allclose(policy["returned"], [0.5, 0, 0, 0, 0])
    assert np.allclose(policy["returned_if_solvable"], [1.0, 0, 0, 0, 0])
    assert policy["groups"]["gear/1"]["returned_if_solvable"] is None
    assert panel.baseline(5, [1] * 4)["returned"][0] == pytest.approx(0.5)
    assert panel.baseline(5)["visited"][-1] == pytest.approx(0.5)


def test_replay_requires_matching_predictions(tmp_path):
    runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/evaluate_editor.py"))
    rows = [SimpleNamespace(id="abc", task="drive", group="foo", answer="b", actions=("a", "b"))]
    src = tmp_path / "scores.json"
    raw = dict(id="abc", task="drive", group="foo", answer="b", moves=["b", "a"])
    atomic_json(src, [raw])
    expected = digest(src)
    assert runner["predicted_moves"](src, expected, rows, 2).tolist() == [[1, 0]]
    atomic_json(src, [dict(raw, moves=["a", "a"])])
    with pytest.raises(ValueError, match="Changed"):
        runner["predicted_moves"](src, expected, rows, 2)
    with pytest.raises(ValueError, match="Mismatched"):
        runner["predicted_moves"](src, digest(src), rows, 2)
