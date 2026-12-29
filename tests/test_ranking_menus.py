"""Pre-response checks on withheld drawings, proposal ancestry and exclusion rules."""

from collections import Counter
from copy import deepcopy

import pytest

from nanollm.workshop import ranking_menus as k


def test_census():
    rows, shapes, edits, counts = k.pool()
    assert len(rows) == 335
    assert counts["eligible"] == 335 and sum(counts.values()) == 385
    assert len({r["id"] for r in rows}) == len(rows) == len({r["carbon_sha256"] for r in rows})
    selected = k.read(k.NOMINATED)["nominations"]
    masses = {x["pair_mDa"] for x in selected.values()}
    assert not any(t["pair_mDa"] in masses or t["carbon_sha256"] in selected for t in rows)
    assert all(r["carbon_sha256"] in shapes for r in rows)
    assert sorted(Counter((r["branch"], r["seed"]) for r in rows).values()) == [
        1,
        7,
        20,
        30,
        82,
        195,
    ]
    assert len(edits) == 4588 + 1389


def test_ancestry():
    history = k.q.read(k.HISTORY)
    doc = k.read(k.NOMINATED)
    history["240317"]["once"][0]["parent"] = 11
    with pytest.raises(ValueError, match="history"):
        k.eligible(history, doc, set())
    doc["history_sha256"] = k.q.fingerprint(history)
    with pytest.raises(ValueError, match="ancestry"):
        k.eligible(history, doc, set())


def test_insufficient_or_ambiguous():
    q = dict(features=[5, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert k.qualify(dict(options=[q] * 5)) == "too few choices"
    assert k.qualify(dict(options=[q] * 6)) == "identical description"
    with pytest.raises(ValueError):
        k.qualify(dict(options=[q] * 7))


def test_first_menu(monkeypatch):
    rows, shapes, edits, counts = k.pool()
    first = rows[0]
    a = k.make(first, shapes, edits)
    assert a["spring_A2"] == first["original_A2"] and k.qualify(a) == "eligible"
    monkeypatch.setattr(k, "pool", lambda: ([first], shapes, edits, counts))
    assert k.inventory([a])["distinct_children"] == 6
    changed = deepcopy(a)
    changed["options"][0]["carbon_sha256"] = first["carbon_sha256"]
    for bad in [changed, dict(a, spring_A2=17.0), dict(a, seed=1), dict(a, available=1)]:
        with pytest.raises(ValueError):
            k.inventory([bad])
    new_trade = k.q.pair_key(k.q.edit(a["options"][0]).reversed())
    monkeypatch.setattr(k, "pool", lambda: ([first], shapes, edits | {new_trade}, counts))
    with pytest.raises(ValueError, match="repeated exchange"):
        k.inventory([a])


def test_published_menus():
    pin = "ef1e0df6078103f825e2bdfe67c899c30eabc8f181391ec66589b145aeb17a45"
    rows = k.load(pin)
    assert len(rows) == 335
    assert all(k.rank.invariance(k.rank.game.observe(row)) == 720 for row in rows)
    children, exchanges = k.q.used(rows)
    assert len(children) == 2010
    assert len(exchanges) == 1244
    assert not k.read(k.PLAN)["summary"]["omitted"]
    with pytest.raises(ValueError, match="frozen"):
        k.load("0" * 64)
