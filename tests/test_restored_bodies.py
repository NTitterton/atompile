"""Rebuild real proposals when the upstream machine inputs are installed."""

from __future__ import annotations

from collections import Counter

import pytest

pytest.importorskip("scipy")
pytest.importorskip("ase")

from nanollm.workshop import restored_paths as s
from scripts.workshop import restored_paths as scan


def test_graph_and_formulas():
    try:
        features, old, driver, body = s.inputs()
    except FileNotFoundError as exc:
        pytest.skip(f"Machine assets missing: {exc.filename}")
    actions = s.rule.enumerate_moves(features)
    assert s.rule.stamp(actions) == scan.ORDER
    assert features["paired_gains"] == 43
    assert len(features["labels"]) == 97 and len(features["touches"]) == 39
    adj = s.p.graph()
    old = set(old)
    unique = set()
    for a in actions:
        remove, add = s.rule.paths(features, a)
        unique.add((tuple(sorted(remove)), tuple(sorted(add))))
        assert len(remove) == 24 + len(add)
        assert old.isdisjoint(remove) and old.issuperset(add)
        assert all(set(adj[i]).isdisjoint(add) for i in remove)
    assert len(unique) == 34319
    counts = Counter()
    for a in actions[::1750]:
        try:
            wheel, sites = s.reconstruct(a)
        except s.p.c.Rejected as e:
            counts[str(e)] += 1
            continue
        counts["eligible"] += 1
        assert s.p.c.mass(driver.atoms) + s.p.c.mass(wheel.part.atoms) == 121998151
        assert len(set(sites)) == len(old) + 24
        assert sum(x == 6 for x in body.z[sites]) == len(sites)
        rem, fill = s.rule.paths(features, a)
        assert set(sites) - old == set(rem) and old - set(sites) == set(fill)
    assert counts == {"imbalance": 11, "eligible": 9}
