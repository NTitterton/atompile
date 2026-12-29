"""Exact game costs, boundary factors, balance skips and portable payloads."""

from itertools import product

import numpy as np
import pytest

from atompile import pattern_costs as c


def sample(part="train"):
    sites = ((0, 1, 14, 15), (0, 15), (11, 13), (), (6, 7, 8), (2,), (8, 10), (7, 10)) * 32
    n = sum(4 ** len(x) for x in sites)
    raw = np.random.default_rng(1).integers(
        -5_000_000, 5_000_000, (n, len(c.torques(part))), dtype="<i4"
    )
    raw[::117, 2] = c.encode("unstable")
    return c.Panel(part, sites, raw)


def test_round_trip():
    q = sample()
    raw = q.pack()
    assert c.Panel.unpack(q.part, raw).pack() == raw
    for bad in (
        raw[:-1],
        raw + b"\x00" * 4,
        b"\xff\xff" + raw[2:],
        raw[:20],
        raw[:-4] + b"\xff\xff\xff\x7f",
    ):
        with pytest.raises(ValueError):
            c.Panel.unpack(q.part, bad)
    assert q.info()["stops"]["unstable"] > 0
    assert sum(q.info()["scopes"].values()) == 256
    with pytest.raises(ValueError):
        c.Panel.unpack("test", raw)


def test_projected_and_direct_agree():
    q = sample()
    terms = q.sums()
    table = c.windows(terms)
    for word in ["3" * 16, "0122" * 4, "0003101120330102"]:
        score = c.square(q.at(word)).sum(0)
        idx = c.selected(word)
        assert np.array_equal(table[:, np.arange(16), idx].sum(1), score)
        for j in (0, 1, 15):
            result = c.at_band(q, word, j, frozenset())
            assert result["cost"] == score[2 * j : 2 * j + 8].tolist()
            rejected = c.at_band(q, word, j, {int(word, 4)})
            assert np.array_equal(np.array(result["cost"]) + c.ILLEGAL**2 * 256, rejected["cost"])


def test_choice_order_and_overflow():
    scores = {
        (0, 15): [i**2 for i in range(16)],
        (2, 3): [17 - k for k in range(16)],
        (1,): [5, 0, 0, 6],
    }
    repeated = c.merged([scores, {(): [2**63]}])
    choices = []
    for small in product(range(4), repeat=4):
        word = small * 4
        value = sum(y[c.ring.index(word[i] for i in scope)] for scope, y in repeated.items())
        choices.append((value, c.ring.code(word)))
    (cost, key), (next_cost, other) = sorted(choices)[:2]
    for reverse in (True, False):
        assert c.optimum(repeated, set(), 4, reverse) == dict(
            word=c.game.name(key), cost=cost, skipped=0
        )
        assert c.optimum(repeated, {key}, 4, reverse) == dict(
            word=c.game.name(other), cost=next_cost, skipped=1
        )
    assert c.merged([scores] * 3)[(0, 15)][7] == 147


def test_never_wrap_or_hide_stops():
    ticks = np.full((512, 8), 10**9, dtype="<i4")
    ticks[:, 0] = c.encode("no seat")
    ticks[:, 1] = -c.CLIP
    ticks[1, 2] = c.encode("no bracket")
    r = c.per_load(ticks, True)
    assert r["unclipped"][:4] == [None, 512 * c.CLIP**2, None, 512 * 10**18]
    assert r["clipped"][:4] == [0, 0, 511, 512]
    assert r["missed"][:3] == [512, 0, 1]
    assert r["cost"][:2] == [2 * 512 * c.MISS**2, 512 * (c.ILLEGAL**2 + c.CLIP**2)]
    with pytest.raises(ValueError):
        c.encode(c.MIN)
    for v in (-c.MAX - 1, c.MIN + 7, c.MAX + 1):
        with pytest.raises(ValueError):
            c.square(np.array([v]))


def test_unaligned_scopes():
    for sites in ((0, 4), (12, 13, 15, 0), (0, 2, 15, 2), (0, 1, 2, 3, 4), (3, -1)):
        with pytest.raises(ValueError):
            c.expansion(sites)
    with pytest.raises(ValueError):
        c.band(np.zeros(2), 0)
    with pytest.raises(ValueError):
        c.windows({(0,): np.full((4, 38), 2**62)})
