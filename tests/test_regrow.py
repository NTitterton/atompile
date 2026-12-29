"""Check the composition, mechanics and exact exclusion list on both openings."""

from copy import deepcopy

import numpy as np
import pytest

from nanollm.workshop import regrow as r

SHA = "2dd9d4ce00d908315213bfa68920a52892784b17d1ae52c5872e1a7cefc34b56"


def test_frozen():
    record = r.frozen(SHA)
    assert list(record["starts"]) == list(r.m.STARTS)
    assert record["excluded_shapes"] == 6971 and record["excluded_trades"] == 4588
    assert sorted(record["policies"]) == sorted(r.m.ALL)
    with pytest.raises(ValueError):
        r.frozen("a" * 64)


def test_two_failures():
    cfg = r.settings()
    a, b = r.parents(cfg).values()
    assert a["counts"] == [5906, 3228, 10198]
    assert b["counts"] == [5945, 3232, 10274]
    assert sorted([a["pair_mDa"], b["pair_mDa"]]) == [113514414, 113986875]
    cfg["parents"][1]["floor"] = 60
    with pytest.raises(ValueError):
        r.parents(cfg)


def test_exchange_reversible():
    d = r.frozen(SHA)
    skip = r.exclusions()
    for name, parent in d["starts"].items():
        menu = d["initial"][name]
        ids = np.array(parent["body_carbons"])
        skip.check(parent, menu)
        assert r.restore(parent).atoms.numbers.size == sum(parent["counts"][:2])
        for letter, entry in zip(r.m.LETTERS, menu["options"], strict=True):
            edited, cut = r.q.p.realize(ids, r.q.edit(entry))
            assert r.c.stamp(edited) == entry["carbon_sha256"]
            assert list(r.q.p.composition(cut.part)) == parent["counts"]
            assert edited.tolist() == r.m.drawings.apply({**parent, **menu}, letter)


def test_forbid_opposite_exchange():
    doc = r.read(r.ROOT)
    name = r.m.STARTS[0]
    parent = doc["starts"][name]
    menu = doc["initial"][name]
    first = menu["options"][0]
    pair = r.q.pair_key(r.q.edit(first).reversed())
    for stamps, pairs in [
        ([parent["carbon_sha256"]], []),
        ([first["carbon_sha256"]], []),
        ([], [pair]),
    ]:
        skip = r.Exclusions(frozenset(stamps), frozenset(pairs))
        with pytest.raises(ValueError):
            skip.check(parent, menu)


def test_be_strict_about_drawings():
    d = r.read(r.ROOT)
    body = d["starts"][r.m.STARTS[0]]
    for k in ("pair_mDa", "counts", "carbon_sha256"):
        bad = deepcopy(body)
        bad[k] = 0
        with pytest.raises(ValueError):
            r.restore(bad)
    with pytest.raises(ValueError):
        r.offer(body, set(), r.Exclusions(frozenset(), frozenset()))
