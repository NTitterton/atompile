"""Reproduce past scores and exercise every branch with fictitious finalist memberships."""

from copy import deepcopy

import pytest

from atompile import evolved_players as g
from atompile.fetch import digest

e = g.e


def artificial(n=56):
    prior, plans = g.m.locked(g.q.SCHEDULE)
    rows = [
        dict(name=f"grown-{i:03d}", margin=-i, carbon_sha256=r["carbon_sha256"], inputs=r["inputs"])
        for i, r in enumerate(prior["evaluation"][:n])
    ]
    pred = g.m.checked(g.p.PRED, plans["inputs"][str(g.p.PRED)])
    known = g.c.unpack(g.c.read_archive(pred["archive"]))
    groups = {}
    for j, root in enumerate(e.STARTS):
        groups[root] = {
            a: [rows[i]["carbon_sha256"] for i in range(14 * j + 7 * k, 14 * j + 7 * k + 7)]
            for k, a in enumerate(e.ARMS)
        }
    _, indices, controls = g.q.deck(rows, prior["evaluation"])
    panel = dict(
        search="practice", cases=rows, index=indices, control=controls, groups=groups, sources={}
    )
    tape = g.t.pack({k: v[:256] for k, v in known.items()})
    return panel, tape, pred["decisions"]


def test_order():
    assert g.units([0.1] * 5 + [0.23] * 3) == (10000000000, 119000000000)
    for bad in (None, False, 1.00001, -0.0001, 0.000000000001, float("nan")):
        with pytest.raises(ValueError):
            g.units([bad] * 8)
    with pytest.raises(ValueError):
        g.units([0.5] * 7)


def test_most_vulnerable_sign_and_ties():
    panel, _, _ = artificial()
    table = [[0.2] * 8 for _ in panel["cases"]]
    table[0] = [1.0] * 7 + [0.0]
    table[1] = [0.5] * 8
    table[2] = [0.5] * 7 + [1.0]
    table[3] = table[2]
    data = dict(
        probabilities={k: table for k in g.m.FORECASTS},
        signs=list(e.TAGS),
        names=[x["name"] for x in panel["cases"]],
    )
    result = g.nominations(panel, data)
    assert len(result["jobs"]) == 9
    first, second = e.STARTS[:2]
    assert result["tickets"][first]["margin"] == "grown-000"
    assert result["tickets"][first]["base"] == "grown-002"
    assert result["orders"][first]["base"][:3] == ["grown-002", "grown-003", "grown-001"]
    assert result["orders"][first]["base"][-1] == "grown-000"
    assert result["tickets"][second]["base"] == "grown-014"
    # A top candidate shared by both procedures keeps both tickets.
    test = deepcopy(panel)
    test["groups"][first]["shuffle"][0] = test["groups"][first]["field"][0]
    with pytest.raises(ValueError, match="Unattached"):
        g.nominations(test, data)
    test = deepcopy(panel)
    test["groups"][first]["field"].reverse()
    with pytest.raises(ValueError):
        g.nominations(test, data)
    data["names"].reverse()
    with pytest.raises(ValueError):
        g.nominations(panel, data)


def test_readouts_and_eight_controls():
    panel, tape, expected = artificial()
    doc = dict(panel=panel, revision="r", tokenizer="t", microbatch=4, final_batch=16, tokens={})
    pin = "0" * 64
    runs = [
        dict(
            prefix=dict(plan=g.t.context(pin, doc), sha256="f" * 64, seconds=1),
            order=g.c.order(rev),
            raw=g.t.stamp(tape),
            seconds=2,
        )
        for rev in (False, True)
    ]
    result = g.receipt(pin, doc, tape, runs)
    assert len(e.encode(result)) <= g.t.LIMIT
    assert len(result["jobs"]) <= 24
    assert result["cases"] == 56 and result["checked"] == 9728 and result["scores"] == 77824
    for field in ("probabilities", "inspection"):
        for k, values in expected[field].items():
            assert result["forecasts"][field][k] == values[:56]
    for choices in result["tickets"].values():
        assert set(choices) == set(e.METHODS)
    with pytest.raises(ValueError):
        g.receipt(pin, doc, tape, runs[::-1])
    panel["control"][0] = 0
    with pytest.raises(ValueError):
        g.receipt(pin, doc, tape, runs)


@pytest.mark.skipif(not e.SEARCH.is_file(), reason="Awaiting recorded search")
def test_registered_finalists():
    panel, batch = g.inputs(digest(e.SEARCH))
    assert len(panel["cases"]) <= 56 and len(batch) == 64 and len(panel["control"]) >= 8
    assert all(k["novel"] and k["inputs"]["mass_mDa"] == e.MASS for k in panel["cases"])


@pytest.mark.skipif(not e.QUESTIONS.is_file(), reason="Awaiting new questions")
def test_registered_batch():
    doc = g.board(digest(e.QUESTIONS))
    assert doc["tokens"]["rows"] == 256


@pytest.mark.skipif(not e.CHOICES.is_file(), reason="Awaiting finalist votes")
def test_public_tickets():
    _, votes = g.locked(digest(e.QUESTIONS), digest(e.CHOICES))
    assert votes["scores"] == 77824 and len(votes["jobs"]) <= 24
