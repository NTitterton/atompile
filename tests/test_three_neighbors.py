"""Count every application of the three-neighbor rule, even when a time step disagrees."""

from copy import deepcopy
from itertools import product

import pytest

from atompile import three_neighbors as t
from atompile.fetch import digest


def reasons():
    return t.register("e" * 64, set(), set())


def test_finite_rule():
    assert [sum(t.predict(w, i) for w in t.CODES) for i in t.RATINGS] == [20, 17, 16]
    for w in t.CODES:
        a, b, c = map(int, w)
        if c >= 2:
            answer = [True] * 3
        elif c == 0 or b:
            answer = [False] * 3
        else:
            answer = [True, a == 2, False]
        assert [t.predict(w, i) for i in t.RATINGS] == answer
    for bad in (("120", 3), ("321", 2), ("000", True), ("012", 1), ("313", 5)):
        with pytest.raises(ValueError):
            t.predict(*bad)


def test_intervention_order():
    plan = reasons()
    initial = t.names(plan)
    assert len(initial) == 512 and len({t.current.e.cycle(w) for w in initial}) == 512
    assert len({w[:8] + w[11:] for w in initial}) == 16
    assert [w[8:11] for w in initial] == list(t.CODES) * 16
    altered = deepcopy(plan)
    altered["answers"]["201"][0] = False
    with pytest.raises(ValueError):
        t.names(altered)
    changed = t.register("e" * 64, {t.current.e.cycle(initial[1])}, {int(initial[40], 4)})
    assert not set(initial[:64]) & set(t.names(changed))


def test_wrong_single_step_is_visible():
    plan = reasons()
    table = {
        (w, i, h): t.predict(w[8:11], i) for w, i, h in product(t.names(plan), t.RATINGS, t.STEPS)
    }
    right = t.score(plan, table)
    assert right["perfect"] and right["counts"]["matched"] == 3072
    assert right["exact"] == list(range(16)) and not right["missed"]
    a = plan["words"][2][0]
    b = plan["words"][2][2]
    table[a, 2, "5fs"] = True
    table[b, 3, "1.25fs"] = False
    score = t.score(plan, table)
    assert not score["perfect"] and score["errors"][2] == 2
    assert score["counts"] == dict(
        cases=3072, matched=3070, passed=1696, predicted=1696, false_pass=1, false_fail=1
    )
    assert [k["disagree"] for k in score["by_load"]] == [1, 1, 0]
    assert len(score["exact"]) == 15 and 2 not in score["exact"]
    table[b, 3, "1.25fs"] = 1
    with pytest.raises(ValueError):
        t.score(plan, table)
    table.pop((b, 3, "1.25fs"))
    with pytest.raises(ValueError):
        t.score(plan, table)


def test_prior_records_explain_pattern():
    cfg = t.settings()
    panel = t.d.read(t.old.PLAN, cfg["sources"][str(t.old.PLAN)])
    prior = t.d.read(t.old.RAW, cfg["sources"][str(t.old.RAW)], 36_000_000, packed=True)
    count = 0
    for group in panel["assignments"]:
        for w in group:
            for row in prior[w]:
                if tuple(row["key"]) in t.JOBS:
                    assert t.predict(w[8:11], row["key"][0]) == row["ok"]
                    count += 1
    assert count == 1536


def test_posted_plan():
    if not t.PLAN.exists():
        pytest.skip("Fresh test drawings required")
    doc = t.d.read(t.PLAN, digest(t.PLAN))
    assert len(t.names(doc)) == 512
    assert doc["previous"] == digest(t.current.QUESTIONS)
    assert doc["history"] >= 317521 + 14520 + 7680


def test_posted_result():
    if not t.OUT.exists():
        pytest.skip("Awaiting all direct launches")
    doc = t.d.read(t.OUT, digest(t.OUT))
    assert doc["plan"] == digest(t.PLAN)
    plan = t.d.read(t.PLAN, doc["plan"])
    data = t.d.read(t.RAW, doc["archive"], 22_000_000, packed=True)
    tick = {(w, z["key"][0], z["key"][2]): z["ok"] for w, rows in data.items() for z in rows}
    assert len(tick) == doc["recorded"] == doc["repeated"] == 3072
    assert all(doc[k] == v for k, v in t.score(plan, tick).items())
