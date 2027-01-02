"""Exercise SHA-bound paths, overlapping windows and the three step patterns."""

from __future__ import annotations

from collections import Counter
from itertools import product

import pytest

from atompile import shaft_windows as m


def panel():
    scores = {}
    for w, a, (j, s), t in product(m.test.WHEELS, m.test.SPANS, m.test.STARTS, m.test.STEPS):
        ok = not (j == 3 and s == "cold_reverse" and a == 80.75 and t == m.prior.FINE)
        scores[w, a, j, s, t] = dict(
            ok=ok, work_eV=(a - 77.0 + m.test.STEPS.index(t)) if ok else 0.0
        )
    return list(m.coverage(scores))


def test_no_duplicates_or_gaps():
    scheduled = {p: list(m.schedule(p)) for p in m.PARTS}
    assert {p: len(rows) for p, rows in scheduled.items()} == m.PARTS
    keys = [k for cases in scheduled.values() for k, _ in cases]
    assert len(keys) == len(set(keys)) == 1344
    assert set(keys) == set(m.test.REFERENCE) | set(m.test.TRIES)
    ids = [i for _, i in scheduled["reference"]]
    assert ids == sorted(set(ids)) and ids[0] == 0
    assert len({m.source_key(k) for k in keys}) == 384
    for k, _ in scheduled["moved"]:
        assert m.source_key(k) == m.test.template(k)
    for k, _ in scheduled["finer"]:
        assert m.source_key(k) == (k[0], m.ARMS[k[1]], *k[2:4], "1.25fs")
    a = keys[0]
    for i, bad in enumerate(("other", 81, False, "warm", "2fs")):
        with pytest.raises(ValueError):
            m.source_key((*a[:i], bad, *a[i + 1 :]))
    with pytest.raises(ValueError):
        list(m.schedule("unknown"))


def test_same_start_and_relative_offset(monkeypatch):
    def rows(values, name, split):
        assert (name, split) == ("coverage", "recorded")
        yield from values

    monkeypatch.setattr(m.joined, "rows", rows)
    records = panel()
    assert len(records) == 448
    assert sum(v["earlier"] for v in records) == 192
    assert Counter(r["pattern"] for r in records) == {"111": 446, "110": 2}
    groups = list(m.windows(records))
    assert len(groups) == 192
    for w in m.test.WHEELS:
        by = {c: m.matched(records, w, c) for c in m.test.CENTERS}
        assert all(len(v) == 32 for v in by.values())
        assert [sum(t["passed"] for t in v) for v in by.values()] == [32, 32, 31]
        for a, b in zip(by[80.25], by[80.5], strict=True):
            assert a["spans_A"][2:] == b["spans_A"][:3]
            assert a["credit_eV"][2:] == b["credit_eV"][:3]
        (miss,) = [r for r in by[80.5] if not r["passed"]]
        assert (miss["position"], miss["direction"]) == (3, "cold_reverse")
        assert miss["patterns"][-1] == "110"
        assert miss["credit_eV"] == [3.25, 3.375, 3.5, 3.625, 0.0]
    for attr, invalid in (
        ("position", False),
        ("pattern", "100"),
        ("direction", "cold_reverse"),
        ("credit_eV", 5.0),
    ):
        with pytest.raises(ValueError):
            list(m.windows([dict(records[0], **{attr: invalid}), *records[1:]]))
    with pytest.raises(ValueError):
        m.matched(records, m.test.PARENT, 80.4)
    with pytest.raises(ValueError):
        list(m.windows(records[:-1]))
    with pytest.raises(ValueError):
        list(m.windows([*records, *records]))


def test_unseated_requires_no_motion():
    release = dict(angle=None, field=None, error="No initial collision-free mesh")
    data = dict(
        release_json=m.encode(release), record_json="null", id=2, **{k: [] for k in m.SIGNALS}
    )
    assert m.recover(data) == (release, None)
    data[m.SIGNALS[0]].append(1.0)
    with pytest.raises(ValueError):
        m.recover(data)
