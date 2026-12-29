"""Regrow decisions, rejections and budgets using the public opening only."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import regrow as m
from nanollm.workshop import regrow as r


@pytest.fixture
def start():
    a = r.read(r.ROOT)
    k = m.STARTS[1]
    x = a["starts"][k]
    h = a["initial"][k]
    return x, h, m.game.observe({**x, **h})


def fake(obs):
    z = {
        k: [float(x) for x in range(14 if k == "base" else 8 if k.endswith("-tester") else 6)]
        for k in m.policies.PLAYERS
    }
    z["2731504-league"][1] = 100.0
    z["base"][10] = -7.0
    return dict(question=m.question(obs), tokens=320, logits=z)


def test_model_decisions(start):
    _, _, obs = start
    row = fake(obs)
    choices = m.choices(obs, row)
    assert len(choices) == 10
    assert choices["base"]["letters"] == "F"
    assert choices["2731504-league"]["letters"] == "B"
    assert all(("tester" in q) == k.endswith("-league") for k, q in choices.items())
    assert choices["2731504-league"]["tester"] == 4
    assert m.decide("2731504-league", obs, None, row) == choices["2731504-league"]
    row["logits"]["2731504-tester"][0] = 100.0
    decision = m.decide("2731504-league", obs, None, row)
    assert decision["tester"] == 0 and decision["letters"] == "B"


def test_record_integrity(start):
    _, _, obs = start
    row = fake(obs)
    for x in [
        dict(row, question="1" * 64),
        dict(row, tokens=True),
        dict(row, tokens=385),
        dict(row, logits={}),
    ]:
        with pytest.raises(ValueError):
            m.choices(obs, x)
    for bad in [np.nan, np.inf, 1.000000001]:
        row["logits"]["2731503-direct"][4] = bad
        with pytest.raises(ValueError):
            m.choices(obs, row)
    with pytest.raises(ValueError):
        m.decide("base", obs, None)
    with pytest.raises(ValueError):
        m.decide("batch", obs, None, row)


def test_controls(start):
    _, _, obs = start
    rules = r.rules()
    assert [m.decide(p, obs, rules)["letters"] for p in m.RULES] == ["A", "B", "A", "B", "ABCDEF"]
    with pytest.raises(ValueError):
        m.decide("missing", obs, rules)
    with pytest.raises(ValueError):
        m.Registered(np.zeros(25))
    with pytest.raises(ValueError):
        m.Registered([np.inf] * 26)


def test_only_strict_improvements():
    assert m.keep(1.0, "B", [dict(score_A2=1.0)]) == (1.0, None)
    assert m.keep(1.0, "F", [dict(score_A2=0.1)]) == (1.0, None)
    assert m.keep(1.0, "C", [dict(error=m.ERRORS[1])]) == (1.0, None)
    results = [dict(score_A2=x) for x in [0.2, 1.2, 1.201, 1.201, 1.2, 1.0]]
    results[1] = dict(error=m.ERRORS[0])
    assert m.keep(1.0, m.LETTERS, results) == (1.201, "C")
    for rows in [
        [],
        results,
        [dict(error="other")],
        [dict(score_A2=0.12345678)],
        [dict(score_A2=np.nan)],
    ]:
        with pytest.raises(ValueError):
            m.keep(1.0, "E", rows)


def test_attempted_and_unattempted(start):
    x, h, obs = start
    a = m.Trajectory(m.STARTS[1], "first", x, h["spring_A2"])
    assert a.options(h) == obs and a.remaining == 36
    d = m.decide("first", obs, r.rules())
    with pytest.raises(ValueError):
        a.advance(h, dict(letters=m.LETTERS), [dict(score_A2=1.0)] * 6)
    a.advance(h, d, [dict(error=m.ERRORS[0])])
    assert a.body == x and a.remaining == 35 and h["options"][0]["carbon_sha256"] in a.seen
    assert h["options"][1]["carbon_sha256"] not in a.seen
    with pytest.raises(ValueError, match="Repeated"):
        a.options(h)
    with pytest.raises(ValueError):
        a.summary()


def test_batch_and_early_stop(start):
    x, h, obs = start
    a = m.Trajectory(m.STARTS[1], "batch", x, h["spring_A2"])
    items = [dict(score_A2=v) for v in [200.0, 251.0, 251.0, 201.0, 245.0, 245.0]]
    a.advance(h, m.decide("batch", obs, None), items)
    assert a.remaining == 30 and a.body["carbon_sha256"] == h["options"][1]["carbon_sha256"]
    assert x["carbon_sha256"] == h["carbon_sha256"] and a.score == 251.0
    blocked = dict(
        options=[],
        rejections={"imbalance": 7},
        available=7,
        carbon_sha256=a.body["carbon_sha256"],
        spring_A2=251.0,
    )
    assert a.options(blocked) is None
    with pytest.raises(ValueError):
        a.advance(blocked, dict(letters=m.LETTERS), items)
    a.advance(blocked, None, [])
    stats = a.summary()
    assert stats["unused"] == 30 and stats["parent_solves"] == 2
    assert stats["accepted"] == 1 and stats["selections"] == 1 and stats["candidate_solves"] == 6
    with pytest.raises(ValueError):
        a.options(blocked)


def test_tamper_menu(start):
    x, h, _ = start
    a = m.Trajectory(m.STARTS[1], "base", x, h["spring_A2"])
    b = deepcopy(h)
    b["options"][0]["fill"] = b["options"][0]["remove"]
    for bad in [
        b,
        dict(h, spring_A2=1.0),
        dict(h, available=1),
        dict(h, options=h["options"][:5]),
        dict(h, extra=7),
    ]:
        with pytest.raises(ValueError):
            a.options(bad)
