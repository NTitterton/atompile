"""Use invented results and the historical drawings. New labels require a pinned report."""

import json
from fractions import Fraction
from itertools import permutations

import pytest

from atompile import miss_results as s
from atompile.fetch import digest

m = s.m
GOOD = ["pass"] * 8


def test_last_and_inconclusive():
    assert s.stop(m.ALL, GOOD) == (8, None)
    assert s.stop(m.ALL, GOOD[:7] + ["low"]) == (8, 7)
    mixed = ["invalid", "invalid", "return", "low", *GOOD[4:]]
    assert s.stop(m.ALL, mixed) == (1, 0)
    assert s.stop(m.ALL, mixed, True) == (3, 2)
    record = s.detail([m.ALL] * 3, [GOOD, ["invalid"] * 8, mixed], True)
    assert record["decision"] == ["pass", "unknown", "return"]
    assert s.totals(record, [0, 1, 2]) == dict(
        tests=19,
        saved=5,
        by_budget={"1": 0, "2": 0, "4": 1, "8": 1},
        outcomes={"pass": 1, "unknown": 1, "return": 1},
    )
    with pytest.raises(ValueError):
        s.stop(m.ALL, GOOD[:-1])
    with pytest.raises(ValueError):
        s.stop(m.ALL, ["ungraded"] * 8)
    with pytest.raises(ValueError):
        s.stop([0] * 8, ["invalid"] * 8)


def test_random_cost_exact_enumeration():
    bad = [
        [str(v) for v in row] for row in (GOOD, ["low", "high", *GOOD[2:]], [*GOOD[:7], "invalid"])
    ]
    for valid in False, True:
        d = s.bounds(bad, valid)
        actual = sum(
            next(
                (
                    k
                    for k, i in enumerate(q, 1)
                    if y[i] not in ({"pass", "invalid"} if valid else {"pass"})
                ),
                8,
            )
            for q in permutations(m.ALL)
            for y in bad
        )
        assert Fraction(**d["uniform"]) == Fraction(actual, 40320)
        assert d["no_stop"] == 1 + int(valid)
        assert d["best_possible"] <= d["hindsight_fixed"]["tests"]


def test_match_wins_loss_and_stratum():
    truth = [GOOD, ["invalid", *GOOD[1:]], [*GOOD[:-1], "low"], ["return", "high", *GOOD[2:]]]
    orders = {k: [m.ALL] * 4 for k in m.METHODS}
    orders["league"] = [m.ALL[::-1]] * 4
    x = s.evaluate(orders, truth, {"a": [0, 1], "b": [2, 3], "shared": [2, 1]})
    study = x["study"]
    assert study["difference"] == [0, -7, 7, -6]
    assert study["effect"] == dict(
        saved=-6, fewer=1, more=2, tied=1, histogram={"0": 1, "-7": 1, "7": 1, "-6": 1}
    )
    assert x["valid_only"]["difference"] == [0, 0, 7, -6]
    assert x["valid_only"]["effect"]["saved"] == 1
    assert study["panels"]["shared"]["methods"]["league"]["tests"] == 9
    with pytest.raises(ValueError):
        s.evaluate(orders, truth, {"a": [0, 1, 2]})
    with pytest.raises(ValueError):
        s.evaluate(orders, truth, {"a": [0, 1, 2, 2, 3]})
    with pytest.raises(ValueError):
        s.evaluate(orders, truth, {"a": [0, 1, 2, 3]}, m.settings()["primary"])
    del orders["history-signs"]
    with pytest.raises(ValueError):
        s.evaluate(orders, truth, {"a": [0, 1, 2, 3]})


def test_return_and_validity():
    rows = m.p.read("four-cuts")["results"]
    for r in rows.values():
        why = s.labels(r)
        assert [int(x == "pass") for x in why] == m.p.outcome(r)
    r = next(iter(rows.values()))
    r["valid"] += 1
    with pytest.raises(ValueError):
        s.labels(r)
    r["valid"] -= 1
    r["directions"]["04+"]["load"] = -1070
    with pytest.raises(ValueError):
        s.labels(r)


def test_resample_and_synthetic_fresh_panel():
    board, plan = m.primary()
    groups = {
        k: [i for i, r in enumerate(board["evaluation"]) if r["group"] == k] for k in m.p.FRESH
    }
    cfg = m.settings()["primary"]
    delta = [int(r["group"] == "one") for r in board["evaluation"]]
    assert s.resample(groups, delta, cfg) == dict(
        total=5, p025=5, p975=5, draws=20000, seed=cfg["seed"]
    )
    # A fixed historic sequence on repeated fabricated cases tests the full scale.
    truth = [
        [("invalid", "pass", "high", "pass", "return")[(i + j) % 5] for j in m.ALL]
        for i in range(196)
    ]
    scored = s.evaluate(plan["orders"], truth, groups, cfg)
    assert len(m.p.encode(scored)) < 2_000_000
    assert len(scored["study"]["traces"]["base"]["first"]) == 196
    assert scored["valid_only"]["panels"]["all"]["limits"]["all_pass"] == 0
    assert scored["study"]["effect"]["saved"] == scored["study"]["resampled"]["total"]


@pytest.mark.skipif(not m.REPORT.is_file(), reason="No public First Miss result yet")
def test_published():
    d = json.loads(m.REPORT.read_bytes())
    assert digest(m.ORDERS) == d["schedule"]
    assert m.p.encode(s.grade(d["schedule"], d["measures"], d["scores"])) == m.REPORT.read_bytes()
