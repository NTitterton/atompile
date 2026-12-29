"""Check every chosen drawing before making any atomistic measurements."""

from pathlib import Path

import pytest


@pytest.fixture
def verify(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import swap_twist

    return swap_twist


def test_preserve_unresolved(verify):
    before = dict(mass=0.90, predicted=0.85, measured=[0.76, 0.75])
    after = dict(mass=0.90, predicted=0.86, measured=[0.79, 0.78])
    assert verify.difference(before, after)["measured"] == pytest.approx([0.03, 0.03])
    assert verify.difference(before, dict(mass=0.90, status="unresolved")) is None
    with pytest.raises(ValueError, match="mass"):
        verify.difference(before, dict(after, mass=0.89))


def test_nominees(verify):
    root, prior, doc = verify.fixed()
    active = verify.test
    support = active.supports(active.initial.fixture(verify.s.p.c.stock()[1].base))
    raw = verify.search.read(verify.search.HISTORY)
    import hashlib

    assert hashlib.sha256(raw).hexdigest() == doc["sha256"]
    assert len(doc["selection"]) == 3
    for seed, arms in doc["selection"].items():
        assert list(arms) == ["random", "local"]
        source = root["searches"]["updated"][seed]["choice"]
        assert source["carbon_sha256"] in prior["measurements"]
        for method, q in arms.items():
            _, part = verify.s.recover(q)
            assert support == active.supports(active.initial.fixture(part))
            assert q["pair_mDa"] == source["pair_mDa"]
            assert q["score_A2"] >= source["proxy"]["score_A2"]
            assert q["policy"] == method and str(q["seed"]) == seed
            assert q["charged"] <= 192
