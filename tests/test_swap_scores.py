"""Synthetic swap contrasts and recovery of the previously committed inputs."""

import numpy as np
import pytest

from nanollm.workshop import swap_scores as s

p = s.game
a, b, c, d = p.FLAT


def payment(k):
    return dict(cost=[k * s.SCALE] * 8, illegal=False, clipped=0, missed=0)


def test_comparison():
    scores = [{a: payment(8), b: payment(4), c: payment(12)} for _ in range(480)]
    delta = s.compare(scores, [a] * 480, [b, c, c] * 480, 3)
    assert delta["gap"] == 4 / 3
    assert delta["gap_ticks"] == 480 * 4 * s.SCALE
    assert delta["worse"] == 960
    assert delta["better"] == 480
    assert delta["sites"] == [4 / 3] * 32
    assert [g["gap"] for g in delta["offsets"]] == [4 / 3] * 4
    assert delta["scores"]["worst"] == 28 / 3
    with pytest.raises(ValueError, match="Incomplete"):
        s.compare(scores, [a] * 480, [b] * 480, 3)
    with pytest.raises(ValueError, match="Empty"):
        s.group([])


def test_pure_rules_and_comparisons():
    original = {key: [k for k in p.FLAT for _ in range(120)] for key in p.SOURCES}
    grids = {
        h: {key: [words[p.source(i, h)] for i in range(480)] for key, words in original.items()}
        for h in range(4)
    }
    assert all(set(words) == set(p.FLAT) for words in s.menus(original, grids))
    ledger = [{k: payment(j) for j, k in enumerate(p.FLAT)} for _ in range(480)]
    control = dict(policies=s.baseline(ledger, original))
    crossed = s.contrasts(ledger, original, grids, control)
    assert all(row["measurements"]["choices"]["drawings"] == 1440 for row in crossed.values())
    assert all(row["placement"]["choices"]["drawings"] == 0 for row in crossed.values())
    grids[2]["greedy"] = [a] * 480
    with pytest.raises(ValueError, match="pure feedback"):
        s.contrasts(ledger, original, grids, control)


def test_signed_and_factored():
    t, q, cost = p.tables, s.q, s.c
    tests = np.full((256, 36), 123, dtype="<i4")
    tests[1, 0] = cost.MIN
    pair = (t.Phase(((),) * 256, tests), t.Phase(((),) * 256, np.full_like(tests, 78)))
    terms = sum(cost.windows(panel.sums()) for panel in pair)
    probes = tuple(q.Feedback.measure(a, cost.band(terms, j), 2) for j in range(15))
    blocked = s.b.t.excluded()
    match = t.Match("test", 0, pair, blocked, probes)
    bad = p.g.name(min(blocked))
    values = s.price(match, 0, [a, bad])
    assert values[bad]["illegal"] and values[bad]["missed"] == 1
    assert values[a]["cost"] == match.evaluate(0, a)["cost"]
    assert s.price(match, 14, [a])[a]["missed"] == 0


def test_committed_inputs():
    original, rows = s.submitted()
    assert len(rows) == 480
    for i, r in enumerate(rows):
        physical = {
            w: dict(
                cost=v["cost"],
                illegal=v["illegal"],
                missed=sum(v["missed"]),
                clipped=sum(v["clipped"]),
            )
            for w, v in r["results"].items()
        }
        s.reference(i, r, original, physical)
    with pytest.raises(ValueError, match="submission"):
        s.reference(i, r, original, {})
    assert set(original) == set(p.SOURCES)
    assert all(set(p.FLAT).issubset(words) for words in s.menus(original, None))


def test_control_receipt():
    if not s.BASE.exists():
        pytest.skip("Awaiting the fixed design comparison")
    doc = s.b.sweep.verify_file(s.BASE, s.digest(s.BASE))
    assert doc["archive"] == p.ARCHIVE
    assert doc["published"] == p.RESULTS
    assert doc["swaps"] is doc["controls"] is None
    assert set(doc["policies"]) == set(p.SOURCES)
    for row in doc["policies"].values():
        assert row["together"]["choices"]["pairs"] == 1440
        assert row["original"]["trials"] == 480
        assert set(row["uniform"]) == set("0123")
