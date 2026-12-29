"""Whole Pattern reuses the fixed marker readout for a single request."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from nanollm.workshop import pattern_player as p

g = p.g
SEED = g.SEEDS[0]


def inputs():
    raw = {name: np.zeros((1, p.choices.width(name)), np.float32) for name in p.choices.PLAYERS}
    raw["base"][0, 65] = 5
    raw["league-" + str(SEED)][0, 31] = 1
    raw["tester-" + str(SEED)][0, 1] = 6
    raw["tester-" + str(SEED)][0, 2] = 2
    raw = {k: v.tolist() for k, v in raw.items()}
    return {"picks": p.choices.decode(raw, 1)[0]}, raw


def test_recorded():
    doc, raw = inputs()
    entry = p.recorded(doc, raw, "league", SEED)
    move = entry["decision"]
    assert move["word"] == "0" * 7 + "3" + "0" * 8
    assert move["masks"][7] == 899
    assert move["tester"]["index"] == 2
    assert move["tester"]["load_pN_nm"] == 737
    assert move["tester"]["logits"][1] == 1.0
    assert "tester" not in p.recorded(doc, raw, "base", None)["decision"]
    for policy, seed in [
        ("base", SEED),
        ("tester", SEED),
        ("league", None),
        ("direct", float(SEED)),
    ]:
        with pytest.raises(ValueError):
            p.key(policy, seed)
    for role in ("designs", "testers"):
        other = deepcopy(doc)
        k = "league" if role == "designs" else "tester"
        other["picks"][role][p.a.label(SEED, k)][0] = None
        with pytest.raises(ValueError):
            p.recorded(other, raw, "league", SEED)


def test_group():
    refs = g.requests("test")
    for index in (0, 15, 16, 479):
        prompts, j, micro = p.context(refs[index], index)
        assert (len(prompts), j, micro) == (16, index % 16, 4)
        assert prompts[j] == g.prompt(refs[index])
    with pytest.raises(ValueError):
        p.context(refs[1], 0)
    assert p.context(refs[0], None) == ([g.prompt(refs[0])], 0, 1)
    with pytest.raises(ValueError):
        p.context(refs[-1], -1)


def test_query(monkeypatch):
    doc, raw = inputs()
    calls = []

    class Player:
        def __init__(self, net, codec):
            self.key = "base"

        def use(self, name):
            self.key = name

        def __call__(self, x, lengths):
            calls.append(self.key)
            out = torch.zeros((len(x), 72), dtype=torch.float32)
            sl = (
                slice(64, None)
                if self.key.startswith("tester-")
                else slice(0, p.choices.width(self.key))
            )
            out[3, sl] = torch.tensor(raw[self.key][0])
            return out

    monkeypatch.setattr(p.r, "Player", Player)
    q = g.requests("test")[0]
    states = p.fit.States(torch.ones(16, 1), torch.ones(16, 17))
    for policy, seed in (("league", SEED), ("base", None), ("supervised", SEED)):
        calls.clear()
        out = p.single(None, None, states, 3, q, policy, seed, p.a.label, lambda **k: None)
        assert out["decision"] == p.recorded(doc, raw, policy, seed)["decision"]
        assert calls[-1] == p.key(policy, seed)
        assert len(calls) == (3 if policy == "league" else 1)
