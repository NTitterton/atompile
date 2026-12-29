"""A submitted tooth is never changed, even in a forbidden combination."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import pattern_choices as p


def rows(n):
    return {k: np.zeros((n, p.width(k)), dtype=np.float32) for k in p.PLAYERS}


def test_tester_and_designer():
    raw = rows(5)
    name = p.a.DESIGNERS[1]
    raw[name][0, ::4] = 1
    raw[name][0, 1:4] = 2
    raw[name][0, 63] = 3
    raw["base"][:, 64:] = np.arange(8)
    for key in p.a.TESTERS:
        raw[key][:] = [3, 0, 0, 0, 0, 0, 0, 9]
    record, prob = p.decode(raw, 5)
    assert record["designs"][name][0] == "1" + "0" * 14 + "3"
    assert record["designs"]["base"] == ["0" * 16] * 5
    assert record["ties"]["base"] == 80
    assert record["ties"][name] == 65
    assert record["unique"][name] == 2
    assert record["logits"] == 672 * 5
    for k in p.a.TESTERS:
        assert record["testers"][k] == [0] * 5
        assert record["ties"][k] == 0
        np.testing.assert_allclose(prob[k].sum(1), 1)
        assert (prob[k][:, 0] > prob[k][:, 7]).all()


def test_controls():
    raw = rows(p.N)
    picks, _ = p.decode(raw, p.N)
    example = dict(word="0123" * 4, missed=0, skipped=0)
    data = p.teacher.summarize([example] * 1024, {str(i): example for i in range(8)})
    report = dict(training="train", spec="spec", ledger="lock")
    train = dict(**report, solutions=data)
    train["controls"] = p.teacher.controls(train)
    report.update(questions=p.N, picks=picks, controls=deepcopy(train["controls"]))
    designs, testers, _ = p.verify(report, raw, train)
    assert set(designs) == set(p.ALL) and set(testers) == set(p.a.TESTERS)
    assert picks["logits"] == 322560
    report["controls"]["nearest"][0] = "3333" * 4
    with pytest.raises(ValueError):
        p.verify(report, raw, train)
    report["controls"] = deepcopy(train["controls"])
    report["picks"]["testers"][p.a.TESTERS[0]][4] = False
    with pytest.raises(ValueError):
        p.verify(report, raw, train)


@pytest.mark.parametrize("bad", [True, "2", 1e200, 0.1, float("nan"), float("inf")])
def test_noncanonical(bad):
    key = p.a.TESTERS[0]
    with pytest.raises(ValueError):
        p.values(key, [[bad] + [0] * 7], 1)


def test_damaged():
    raw = rows(1)
    with pytest.raises(ValueError):
        p.decode(raw, 2)
    raw.pop("base")
    with pytest.raises(ValueError):
        p.decode(raw, 1)
    with pytest.raises(ValueError):
        p.width("invented")
