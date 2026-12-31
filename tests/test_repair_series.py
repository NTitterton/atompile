"""Independently test edit distance, sequential eligibility and installation rules."""

import itertools
import random

import numpy as np
import pytest

from atompile import repair_series as s

g = s.g
OK = s.Exclusions(frozenset(), frozenset())
A = "0" * 16


def outcome(n):
    return s.s.Outcome(2**n - 1, 0, "f" * 64)


@pytest.mark.parametrize("k", [0, 1, 2, 3, 4, 5, 6, 7, 8, 16])
def test_radius_two_paths(k):
    key = int("3" * k + "0" * (16 - k), 4)
    assert s.overlaps(np.array([0], dtype=np.uint32), key) == (k <= 6)
    assert not s.overlaps(np.array([], dtype=np.uint32), key)


def test_overlaps_when_rotated():
    rng = random.Random(90328711)
    left = [s.s.name(rng.getrandbits(32)) for _ in range(24)]
    old = np.array([v for w in left for v in g.spins(w)], dtype=np.uint32)
    samples = left + [s.s.name(rng.getrandbits(32)) for _ in range(64)]
    for candidate in samples:
        same = any(
            16 - sum(x == y for x, y in zip(w[i:] + w[:i], candidate, strict=True)) <= 6
            for i in range(16)
            for w in left
        )
        assert s.overlaps(old, int(candidate, 4)) == same
    for key in [1.0, True, -1, 2**32]:
        with pytest.raises(ValueError):
            s.overlaps(old, key)


def test_reject_then_install_then_choose_again():
    path = s.Route(A, A)
    order = list(range(48))
    proposal = path.propose(order, OK)
    x, y = "1" + "0" * 15, "2" + "0" * 15
    assert proposal == dict(parent=A, action=0, eligible="f" * 12, target=x)
    # Losing and gaining one launch leaves the gear unchanged.
    observations = {A: outcome(1), x: s.s.Outcome(2, 0, "a" * 64), y: outcome(4)}
    path, record = path.apply(proposal, observations)
    assert record == dict(gain=1, loss=1, accepted=False, starts=1)
    assert path.current == A
    again = path.propose(order, OK)
    assert int(again["eligible"], 16) == (2**48 - 2) and again["action"] == 1
    path, record = path.apply(again, observations)
    assert record == dict(gain=3, loss=0, accepted=True, starts=4)
    assert path.current == y
    assert path.propose(order, OK)["action"] == 2
    assert path.propose(order, OK, fixed=True)["action"] == 3
    with pytest.raises(ValueError):
        path.apply(again, observations)
    with pytest.raises(ValueError):
        s.Route(A, y, (y, x, y))
    with pytest.raises(ValueError):
        path.propose(order[:-1] + [0], OK)


def test_history_balance_and_pass():
    route = s.Route(A, A)
    choices = g.edits(A)[1:]
    banned = s.Exclusions(
        frozenset({s.previous.cycle(choices[9])}), frozenset({int(choices[1], 4)})
    )
    assert route.propose(list(range(48)), banned)["action"] == 2
    all_banned = s.Exclusions(frozenset(map(s.previous.cycle, choices)), frozenset())
    no = route.propose(list(range(48)), all_banned)
    assert no["action"] is None
    route, record = route.apply(no, {A: outcome(3)})
    assert route.tried == (None,) and route.current == A
    assert record == dict(gain=0, loss=0, accepted=False, starts=3)
    with pytest.raises(ValueError):
        route.apply(dict(no, eligible="1"), {A: outcome(3)})


def test_order_and_randomness():
    rule, table = s.conditions()
    w = ["0123" * 4, "0011" * 4, "0201" * 4, "3" * 16]
    for name, scores in zip(w, rule.scores(w), strict=True):
        assert s.descending(scores)[0] == np.argmax(scores)
        assert s.table_order(name, table)[0] == g.suggest(table, name)
    assert s.descending(np.ones(48)) == list(range(48))
    J = list(itertools.product(range(s.N), s.ROUNDS))
    orders = {(i, k): s.random_order(i, k) for i, k in J}
    assert len(set(map(tuple, orders.values()))) == 3 * s.N
    assert all(sorted(v) == list(range(48)) for v in orders.values())
    assert {(i, k): s.random_order(i, k) for i, k in reversed(J)} == orders
    for i, k in [(True, 1), (-1, 1), (128, 3), (0, 0), (1, 4)]:
        with pytest.raises(ValueError):
            s.random_order(i, k)


def test_costs_and_no_cross_policy_feedback():
    drawings = [s.s.name(i) for i in range(s.N)]
    paths = s.new_paths(drawings)
    assert s.queries(paths, {}) == drawings
    assert s.queries(paths, dict.fromkeys(drawings)) == []
    # Every policy tries the same move on a single drawing. Count each
    # proposal but schedule only one new simulator call.
    short = {k: [v[0]] for k, v in paths.items()}
    w = drawings[0]
    seen = {w: outcome(5)}
    item = short["fixed"][0].propose(list(range(48)), OK)
    decisions = {k: [item.copy()] for k in s.POLICIES}
    assert s.needed(decisions, seen) == [item["target"]]
    seen[item["target"]] = outcome(3)
    assert not s.needed(decisions, seen)
    special = short["league"][0].propose(list(reversed(range(48))), OK)
    decisions["league"] = [special]
    seen[special["target"]] = outcome(8)
    updated, reports = s.advance(short, decisions, seen)
    assert sum(r[0]["accepted"] for r in reports.values()) == 1
    assert updated["league"][0].current == special["target"]
    assert updated["fixed"][0].current == w
    assert short["league"][0].tried == ()
    assert (
        special["target"]
        == updated["neighbors"][0].propose(list(reversed(range(48))), OK)["target"]
    )


def test_packed_words():
    names = ["0" * 16, "1" * 16]
    pairs = [[w, outcome(1).pack()] for w in names]
    assert list(s.readings(names, pairs)) == names
    for rows in [pairs[:1], pairs[::-1], pairs + pairs, pairs[:1] * 2]:
        with pytest.raises(ValueError):
            s.readings(names, rows)
    for i, b in ((-1, False), (4, True), (True, True), (0, True)):
        with pytest.raises(ValueError):
            s.nominal(i, b)
