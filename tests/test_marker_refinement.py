"""The same physical decision must score the same for every policy and order."""

import hashlib

import numpy as np
import pytest

from atompile import marker_refinement as g
from atompile.fetch import digest

d, r = g.d, g.r


def prompts():
    original = r.p.design(r.settings()["sources"][str(d.PLAN)])["test"]
    return sorted(original, key=d.holes)


def entry(cases):
    mask = sum(1 << i for i in cases)
    data = np.array([[1_000_000, v, v] for _, v in sorted(cases.items())], np.int64).reshape(-1, 3)
    return r.score.Result((r.score.ALL,) * 4 + (mask,), data, "a" * 64).pack()


def test_physical_answers():
    methods = g.settings()["methods"]
    first = {"designer": {k: [i] * 480 for i, k in enumerate(("league", "fixed", "supervised"))}}
    later = {"designer": {"league": [7] * 480}}
    new = {"shuffled": first, "reversed": later}
    old = {"shuffled": {"designer": {"mixed-league": [3] * 480}}}
    local = {"indices": {"local": [15] * 480}}
    answers = g.submitted(methods, new, old, local)
    assert [answers[k][479] for k in g.METHODS] == ["00", "03", "01", "02", "13", "33"]
    for bad in (True, 0.1, -1, 16):
        local["indices"]["local"][0] = bad
        with pytest.raises(ValueError):
            g.submitted(methods, new, old, local)


def test_flip_counts_have_direction():
    a = np.array([1, -1, 0, 0, 1])
    b = np.array([-1, 0, 1, 1, 1])
    assert g.transitions(a, b) == [[0, 1, 0], [0, 0, 2], [1, 0, 1]]
    with pytest.raises(ValueError):
        g.transitions(a, b[:3])


def test_control_and_shared_answers():
    forms = prompts()
    answers = {k: ["00"] * 480 for k in g.METHODS}
    answers[g.PRIMARY][0] = "01"
    words = g.roster(forms, answers)
    assert len(words) == 482 and words[0] == d.REFERENCE
    coarse = {k: dict(credits=[1] * 480) for k in g.METHODS}
    coarse[g.PRIMARY]["credits"][0] = 0
    plan = dict(
        forms=forms, actions=answers, coarse=coarse, words=words, launches=1280 * len(words)
    )
    rows = {w: {s: entry({0: 2}) for s in r.STEPS} for w in words}
    rows[d.REFERENCE] = {s: entry({3: 999}) for s in r.STEPS}
    alt = d.complete(forms[0], "01")
    rows[alt] = {r.STEPS[0]: entry({0: 7, 1: 8, 2: 30}), r.STEPS[1]: entry({0: 6, 1: 8})}
    doc = g.grade(plan, rows)
    assert not doc["improved"]
    assert doc["unique"] == 481
    assert doc["policies"][g.PRIMARY]["robust"] == 481
    assert doc["policies"][g.PRIMARY]["credit"] == 480 * 4 + 25
    pair = doc["against"][g.CONTROL]
    assert pair["change"] == 25 and pair["shared_change"] == 9 and pair["gained"] == 1
    assert pair["transitions"] == [[0, 0, 1], [0, 479, 0], [0, 0, 0]]
    with pytest.raises(ValueError):
        g.grade(plan | dict(launches=0), rows)
    with pytest.raises(ValueError):
        g.grade(plan | dict(words=words[::-1]), rows)
    del rows[d.REFERENCE]
    with pytest.raises(ValueError):
        g.grade(plan, rows)


def test_one_based_limits():
    questions = prompts()
    weights = np.arange(480, dtype=np.int64) ** 2 - 70000
    delta = {key: weights.copy() for key in g.METHODS[1:]}
    delta["local"][:] = 0
    delta["fixed"] = -weights
    ticket = g.sensitivity(questions, delta)
    assert ticket["seed"] == 270102811 and ticket["draws"] == 20000
    rng = np.random.default_rng(270102811)
    chunks = []
    for _ in range(20):
        draw = rng.integers(4, size=(1000, 480))
        chosen = draw + 4 * (np.arange(480) // 4)
        chunks.extend(weights[chosen].sum(axis=1).tolist())
    totals = sorted(chunks)
    check = ticket["bands"][g.CONTROL]
    assert check["sha256"] == hashlib.sha256(np.asarray(chunks, dtype="<i8").tobytes()).hexdigest()
    assert check["limits"] == [totals[499], totals[19500]]
    assert ticket["bands"]["fixed"]["limits"] == [-totals[19500], -totals[499]]
    assert ticket["bands"]["local"]["interval"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        g.sensitivity(questions[::-1], delta)
    with pytest.raises(ValueError):
        g.sensitivity(questions, {**delta, "local": weights.astype(float)})


def test_recover_original_choices():
    doc = g.plan()
    assert doc["launches"] == 1280 * len(doc["words"])
    assert (
        sum(
            x == y
            for x, y in zip(doc["actions"]["separate"], doc["actions"]["ordinary"], strict=True)
        )
        == 83
    )
    assert sum(doc["coarse"]["separate"]["counts"]) == 34763
    assert sum(doc["coarse"]["ordinary"]["counts"]) == 34605
    if g.PLAN.is_file():
        assert g.locked(digest(g.PLAN)) == doc


def test_release():
    if not g.REPORT.exists():
        pytest.skip("Pending registered choices and trajectories")
    result = g.checked(digest(g.REPORT))
    assert result["questions"] == 480 and result["denominator"] == 480 * 2 * 128 * 1_000_000
    assert result["launches"] == 1280 * (result["unique"] + 1)
    assert all(v["win"] + v["tie"] + v["loss"] == 480 for v in result["against"].values())
