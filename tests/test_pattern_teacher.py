"""One teacher per training game, even for tied optima or missed poses."""

import numpy as np
import pytest

from atompile import pattern_teacher as t


def test_exact_integer_targets():
    costs = {(0,): [0, 2, 2, 2], (1,): [0, 3, 3, 3], (15,): [3, 1, 2, 3], (0, 1): [0] + [1] * 15}
    for reverse in (False, True):
        result = t.hindsight(costs, {1}, reverse)
        assert result["hindsight"] == dict(cost=1, word="0" * 14 + "11", skipped=1)
        assert result["uniform"]["word"] == "0" * 16
        assert result["period-four"]["word"] == "0001" * 4


def test_mean_training_reference():
    # Include a constant factor with a missed pose. It must cancel in the ordering only.
    x = np.full((259, 38), 1000, dtype="<i4")
    x[:4, ::2] = np.array([4, 1, 2, 3])[:, None] * 1000
    x[4, 0] = t.c.MIN
    panel = t.c.Panel("train", ((15,),) + ((),) * 255, x)
    r, aggregate = t.solve(panel, set())
    assert len(r) == 16
    assert [v["missed"] for v in r] == [1] + [0] * 15
    assert {v["word"] for v in r} == {"0" * 15 + "1"}
    assert t.c.optimum(aggregate, set())["cost"] == sum(v["cost"] for v in r)


def test_control_modes_and_nearest():
    assert t.mode(["2" * 16, "3" * 16]) == "2" * 16
    assert t.mode(["3" * 16, "2" * 16, "3" * 16]) == "3" * 16
    with pytest.raises(ValueError):
        t.mode([])
    train = t.game.requests("train")

    def answer(i):
        return {"word": str(i % 4) * 16, "skipped": 0, "missed": 0}

    regs = {str(i): answer(1 + i) for i in range(8)}
    targets = [answer(q.register) for q in train]
    x = t.summarize(targets, regs)
    picks = t.controls({"solutions": x})
    assert tuple(picks) == t.RULES
    for i, q in enumerate(t.game.requests("test")):
        assert picks["register-mode"][i] == picks["nearest"][i] == answer(q.register)["word"]
        assert picks["register-optimum"][i] == answer(1 + q.register)["word"]
    x["mode"] = "1" * 16
    with pytest.raises(ValueError):
        t.controls({"solutions": x})
