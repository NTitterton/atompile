"""Independent chain replays must use physical pairs, identical codes and exact logits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from atompile import chain_lookup as lib

q = lib.q


def example():
    parent = "e" * 64
    raw = [
        [-1, [0, 1], 1, 251, -3, 8],
        [-1, [2, 3], 359, 251, -3, 8],
        [1, [8, 9], 206, 300, 3, 3],
        [1, [6, 7], 37, 401, 21, 13],
    ]
    chains = sorted(raw, key=lambda c: lib.api.order(parent, c[0], c[1]))
    a, b, c, d = [chains.index(k) for k in raw]
    return dict(
        id="test", parent=parent, chains=chains, pairs=[[a, d], [a, c], [b, d]], screen="T+++"
    )


def data():
    row = example()
    panel = lib.task.catalog([row])
    labels = panel.labels
    assert len(labels) == 3
    rng = np.random.default_rng(84)
    values = {k: rng.normal(size=(len(labels), n)).astype("f4") for k, n in q.READS.items()}
    return row, panel, values


def test_decoder_reproduces_both_players():
    row, panel, raw = data()
    tags = {w: i for i, w in enumerate(panel.labels)}
    proposal, attacks, _ = q.decide(
        [row], {v: lib.task.catalog([row], order=v) for v in q.VIEWS}, raw
    )
    for player in q.DESIGNERS:
        item = lib.query(row, player, tags, raw)
        choice = item["decision"]
        assert choice["action"] == proposal["designers"][player][0]
        a, b = lib.api.exchange(row, choice["action"])
        assert list(a) == choice["remove"] and list(b) == choice["fill"]
        if "tester" in choice:
            tester = choice["tester"]
            assert tester["sector"] == proposal["testers"][tester["player"]][0]
            assert tester["logits"] == attacks[tester["player"]][0].tolist()
        check = dict(ids=["test"], answers={"shared": proposal})
        assert lib.check_action(item, check, 0, "shared") == item
    assert lib.cached(row, "prior") == lib.query(row, "prior", tags, raw)


def test_unknown_codes_and_rounded_ties():
    row, panel, raw = data()
    tags = {w: i for i, w in enumerate(panel.labels)}
    with pytest.raises(ValueError, match="unobserved"):
        lib.query(row, "base", {}, raw)
    with pytest.raises(ValueError):
        lib.query(row, q.TESTERS[0], tags, raw)
    with pytest.raises(ValueError):
        lib.query(row, lib.DEFAULT, tags, {"base": raw["base"]})
    raw["base"].fill(3)
    tied = lib.query(row, "base", tags, raw)["decision"]
    assert tied["ties"] == 3 and tied["action"] == 0
    raw["base"][0, 0] = np.nan
    with pytest.raises(ValueError):
        lib.query(row, "base", tags, raw)
    with pytest.raises(ValueError):
        lib.dictionary(list(tags), raw, "d" * 64)


def test_more_than_one_candidate_can_share_a_code():
    row, panel, raw = data()
    tags = {w: i for i, w in enumerate(panel.labels)}
    chosen = lib.query(row, lib.DEFAULT, tags, raw)
    ids = chosen["chain_index"]
    assert len(set(ids)) == 3
    player = chosen["decision"]["tester"]["player"]
    delta = q.a.test_logits(raw[player], raw["sectors"])
    assert np.array_equal(delta[sorted(ids)].mean(0), chosen["decision"]["tester"]["logits"])
    assert not np.array_equal(delta.mean(0), chosen["decision"]["tester"]["logits"])


def test_live_reads_base_before_adapter(monkeypatch):
    import torch

    from nanollm.workshop import chain_player as module

    row, panel, values = data()
    labels = {w: i for i, w in enumerate(panel.labels)}
    calls = []

    class Agent:
        name = None

        def __init__(self, *args):
            pass

    def score(model, hidden, check, role):
        which = model.name or ("base" if role == "design" else "sectors")
        calls.append(which)
        return torch.from_numpy(values[which])

    def load(model, branch, arm, seed):
        model.name = f"{branch}-{arm}-{seed}"

    def encode(codec, batch, *, full):
        assert full and batch.labels == panel.labels
        return torch.zeros((1, 127)), torch.zeros((3, 9)), {}

    def prefill(net, ids, check, batch):
        assert batch == module.p.MICRO and ids.shape == (3, 136)

    monkeypatch.setattr(module.p, "native", score)
    monkeypatch.setattr(module.r.model, "Player", Agent)
    monkeypatch.setattr(module.enc, "encode", encode)
    monkeypatch.setattr(module.p.cache, "prefill", prefill)
    item = module.direct(None, None, row, lib.DEFAULT, load, None)
    assert item == lib.query(row, lib.DEFAULT, labels, values)
    assert calls == ["base", "sectors", lib.DEFAULT, "guided-tester-2731503"]


def test_checked_inventory_and_fixed_choice():
    if not Path("reports/exchange-parents.json.gz").exists():
        pytest.skip("Need the public inventories")
    rows = lib.inventories()
    assert len(rows) == 440
    answer = lib.replay(0, "prior")
    assert answer["id"] == rows[0]["id"] and answer["decision"]["player"] == "prior"
    with pytest.raises(ValueError):
        lib.replay(440, "prior")


def test_proposals_without_outcomes():
    if not Path("reports/single-choices.json").exists():
        pytest.skip("Before single-chain submissions")
    for player, way, i in (
        (lib.DEFAULT, "shared", 0),
        ("isolated-league-2731505", "unshared", 439),
    ):
        answer = lib.replay(i, player, way=way)
        assert len(answer["decision"]["remove"]) == len(answer["decision"]["fill"])
        assert 0 <= answer["decision"]["tester"]["sector"] < 8
