import itertools
import math

import numpy as np
import pytest

from atompile.tasks import Example
from nanollm.posttrain.arena import Payoffs
from nanollm.posttrain.controls import Controls, max_pmf, random_k


@pytest.mark.parametrize("count", [1, 2, 4, 6])
def test_random_baseline_matches_enumeration(count):
    utility = np.asarray([0.4, 0.4, -0.7, 0.2, 0.1, 0.05])
    feasible = utility > 0.15
    trials = np.asarray(list(itertools.combinations(range(len(utility)), count)))
    assert len(trials) == math.comb(len(utility), count)
    result = random_k(utility, feasible, count)
    assert result == pytest.approx(
        (utility[trials].max(axis=1).mean(), feasible[trials].any(axis=1).mean())
    )
    assert max_pmf(len(utility), count).sum() == pytest.approx(1)


def test_context_gain_matches_all_permutations(monkeypatch):
    scores = np.asarray([[0.8, -0.3, 0.5], [-0.3, 0.7, -0.6], [-0.5, -0.1, 0.8]])

    def synthetic(ex):
        v = scores[ex.source_rows[0]][:, None]
        return Payoffs(ex.actions, v, v > 0, 0, 0)

    monkeypatch.setattr("nanollm.posttrain.controls.game_for", synthetic)

    def rows(split):
        return [
            Example(
                split,
                split + "-part",
                "gear",
                "unit",
                split,
                (i,),
                split + str(i),
                ("A", "B", "C"),
                code,
            )
            for i, code in enumerate("ABC")
        ]

    train, valid = rows("train"), rows("validation")
    controls = Controls(train, valid, k=2)
    assert controls.baselines()["priority"]["gear"]["frequency"] == ["A", "B"]
    records = [
        dict(
            id=r.id,
            task=r.task,
            group=r.group,
            answer=r.answer,
            moves=[r.answer, r.actions[(i + 1) % 3]],
            utility=float(scores[i, i]),
        )
        for i, r in enumerate(valid)
    ]
    actual = controls.score(records)["gear"]["summary"]
    slate = np.asarray([[0, 1], [1, 2], [2, 0]])
    draws = [
        scores[np.arange(3)[:, None], slate[list(perm)]]
        for perm in itertools.permutations(range(3))
    ]
    assert actual["greedy"] == pytest.approx(np.diag(scores).mean())
    assert actual["shuffled"] == pytest.approx(np.asarray(draws)[:, :, 0].mean())
    assert actual["shuffled_k"] == pytest.approx(np.asarray(draws).max(axis=-1).mean())
    assert actual["context_gain"] > 0.4
    records[-1]["moves"] = ["C", "C"]
    with pytest.raises(ValueError):
        controls.score(records)
    with pytest.raises(ValueError):
        Controls(valid, train, k=2)
