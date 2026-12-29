"""Check a displacement and a flow without solving the optimization again."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def bound(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import body_limit

    return body_limit


def test_invalid_witness(bound):
    for rows in ([1, 2.0], [-(2**46), 3], [9], [8, True]):
        with pytest.raises(ValueError, match="bounded"):
            bound.integers(rows, (2,))
    with pytest.raises(ValueError, match="budgets"):
        bound.pack(None, {}, {})


def test_certificate(bound, monkeypatch):
    st = bound.m.stock()
    monkeypatch.setattr(bound, "BUDGETS", (90,))
    monkeypatch.setattr(bound, "REPEATS", 1)
    w, index = bound.hunt(st, 90)
    doc, raw = bound.pack(st, {"90": w}, {"90": index})
    monkeypatch.setattr(bound.m, "maximum_flow", None)
    monkeypatch.setattr(bound.m.springs, "response", None)
    assert bound.check(st, doc, raw) == doc
    altered = copy.deepcopy(doc)
    altered["bounds"][0]["flow"] += 10
    with pytest.raises(ValueError, match="Changed proof"):
        bound.check(st, altered, raw)
    altered = json.loads(raw)
    a = altered["90"]["allocation"]
    a[int(np.argmax(a))] = w["price"] + 1
    with pytest.raises(ValueError, match="allocation"):
        bound.check(st, doc, bound.m.cuts.encode(altered))
    with pytest.raises(ValueError, match="Unknown|Invalid"):
        bound.pack(st, {"90": w}, {"90": -1})


def test_inverting(bound):
    from fractions import Fraction
    from types import SimpleNamespace

    rule = SimpleNamespace(ceiling=200, n=10)
    proof = {"price": 80, "flow": 789}
    keep = bound.necessary_mass(50000, rule, proof, Fraction(157, bound.m.SCALE))
    assert keep == 50000 - 54 * 16043 // 80
    with pytest.raises(ValueError, match="positive"):
        bound.necessary_mass(50000, rule, dict(proof, price=0), Fraction(1))
    assert Fraction("489.1174024") == bound.REFERENCE


def test_published_witnesses(bound):
    import gzip
    import hashlib

    content = bound.REPORT.read_bytes()
    assert (
        hashlib.sha256(content).hexdigest()
        == "646a1cc331f6c6c545d45407513d8d8754e428611aa4a6f95193f67e534c018b"
    )
    raw = gzip.decompress(bound.FLOWS.read_bytes())
    st = bound.m.stock()
    result = bound.check(st, json.loads(content), raw)
    assert result["minimum_mDa_at_target"] == 118081240
    alloc = json.loads(raw)
    for q in result["bounds"]:
        budget = q["percent"]
        assert q["required_mDa"] == st.mass - st.mass * budget // 100
        assert (q["upper_A2"] >= result["target_A2"]) == (budget >= 87)
        assert q["flow"] == sum(alloc[str(budget)]["allocation"])


def test_independent_spring_terms(bound):
    from fractions import Fraction

    st = bound.m.stock()
    _, v = st.original()
    costs, ceiling = bound.m.exact_costs(st, v)
    assert int(costs.sum()) <= ceiling <= int(costs.sum()) + len(costs)
    # Recompute a sample without the common-denominator optimization.
    for k, (i, j) in enumerate(st.edges):
        if k % 199 != 0:
            continue

        def diff(x, i=i, j=j):
            return [
                Fraction(float(a)) - Fraction(float(b)) for a, b in zip(x[i], x[j], strict=True)
            ]

        r, u = diff(st.x), diff(v)
        value = sum(a * b for a, b in zip(r, u, strict=True)) ** 2 / sum(a * a for a in r)
        if k >= len(st.first):
            value /= 4
        assert int(value * bound.m.SCALE) == costs[k]
