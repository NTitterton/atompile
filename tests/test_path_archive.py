"""Rebuild the full screen from a small public-style archive, before any refinement."""

import json

import pytest

from atompile.snapshot import Snapshot
from nanollm.workshop import path_archive as p

n = p.m


def test_inventory():
    assert len(p.MODS) == len(set(p.MODS))
    assert set(n.PLANS.values()) == set(p.DOCS) | {"rules-" + k for k in p.RULES}
    assert len(p.sources()) == len(n.PLANS) + 3
    assert len(p.RAW) == 12
    assert p.EXCLUDED.field("index").type.bit_width >= 32
    assert len(n.order.SCORES) == 16
    assert sum(n.order.m.old.raw.width(k.partition("-")[2] or k) for k in n.order.SCORES) == 864


def original():
    d, h = {}, {}
    for k, name in n.PLANS.items():
        if k in ("fine", "direct"):
            continue
        path = p.sources()[name + ".json"]
        d[k] = json.loads(path.read_bytes())
        h[k] = p.digest(path)
    return d, h


def test_without_refinement(tmp_path):
    d, h = original()
    blocked, drafts, routes, seen = p.attempts(d, h)
    store = p.Package(tmp_path / "archive")
    for name, split, table in p.excluded(blocked):
        p.package.store(store, name, split, split, table)
    inputs = (n.history.request(n.number(i), w, seen[w]) for i, w in enumerate(drafts))
    sheets = [
        ("requests", "test", inputs, p.prior.REQUEST),
        ("attempts", "test", n.attempt_rows(drafts, routes, seen), p.ATTEMPT),
        ("outcomes", "screen", p.screens(), p.OBSERVATION),
    ]
    for name, split, items, schema in sheets:
        p.package.store(store, name, split, split, p.g.table(items, schema))
    for name, split, table in p.decisions(d, drafts, routes, seen):
        p.package.store(store, name, split, split, table)
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    store.finish(card, "test", "requests", {})
    db = Snapshot(store.path)
    rebuilt = n.excluded(db, d["plan"])
    assert rebuilt == blocked
    cases = n.register(db, d, h, rebuilt)
    assert cases == (drafts, routes, {w: value.passed for w, value in seen.items()})
    assert n.gains(d["result"])["neighbors"] == 886
    assert n.gains(d["result"])["original"] == 881
    assert n.gains(d["result"])["league"] == 867
    for i, k in [(0, "league"), (77, "table"), (127, "neighbors")]:
        path = n.follow(db, i, k)
        info = n.ask(db, i)
        assert path.before(1)["prompt"] == info["prompt"]
        for j, z in enumerate(routes[k][i], 1):
            assert path.step(j)["installed"] == z["installed"]
        assert path.step(3)["starts"] - info["initial"] == path.gain
    example = n.follow(db, 6, "league")
    assert example.gain == 9
    for k, expected in [
        ("action", [31, 32, 18]),
        ("gain", [10, 11, 4]),
        ("loss", [10, 5, 1]),
        ("starts", [103, 109, 112]),
    ]:
        assert [row[k] for row in example.moves] == expected
    assert example.before(2)["prompt"] == example.before(1)["prompt"]
    assert not int(example.before(2)["eligible"], 16) & (1 << 31)
    assert set(n.subset(cases)[1]) == set(n.x.REPLAY)
    for j in n.x.ROUNDS:
        start = n.before(db, 6, j)
        assert all(start[k] == v for k, v in example.before(j).items())
        assert start["source"] == [1, 1, 3][j - 1]
        assert len(n.readout(db, start)) == 16
        assert set(start) == {
            "id",
            "draft",
            "policy",
            "turn",
            "current",
            "eligible",
            "prompt",
            "passed",
            "source",
            "offset",
        }
    rows = list(n.joined.rows(db, "predictions", "first"))
    words = d["moves1"]["words"]
    data = n.recover(iter(rows), 1, words)
    data["base"][0][0] += 0.5
    with pytest.raises(ValueError):
        n.scored(1, d, h, words, seen, data, n.x.conditions()[0])
    with pytest.raises(ValueError):
        n.recover(iter(rows[1:]), 1, words)
    with pytest.raises(ValueError):
        n.recover(iter(rows), 2, words)


@pytest.mark.skipif(
    not p.PROOF.exists(), reason="Finish the direct launches and package audit first"
)
def test_release():
    d, h, _ = p.plans()
    check = json.loads(p.PROOF.read_bytes())
    assert check["counts"] == p.counts(d)
    assert check["attempts"] == 3456 and check["launches"] == len(d["direct"]["drawings"]) * 256
    assert check["primary"] == n.gains(d["result"])
    assert check["fine"] == n.gains(d["fine"]["results"]["both"])
    assert check["direct"] == n.gains(d["direct"]["actual"]["results"]["both"])
    assert all(check[k] == v for k, v in p.details().items())
    with pytest.raises(ValueError):
        n.validate(d, {**h, "starts2": h["starts3"]})
