"""Check that the two kinds of ranker choose physical edits on every wording."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nanollm.workshop import ranking_player as p
from nanollm.workshop import ranking_replay as replay

c = p.c
SEED = p.r.seeds()[0]


def sample():
    obs = dict(
        mass_Da=120000,
        score_milli=55555,
        options=[[2, j, 150, 0, 110, 140, 0, 1, 2, 1] for j in (31, 92, 9, 44, 62, 81)],
    )
    z = {
        key: [[0.0] * (10 if key == "base" else 8 if key in c.TESTERS else 2) for _ in range(6)]
        for key in c.PLAYERS
    }
    z[str(SEED) + "-league"][1] = [4.0, 1.0]
    z[str(SEED) + "-league"][2] = [6.0, 4.0]
    z["base"][3][2] = 12.0
    z[str(SEED) + "-tester"][0][0] = 12.0
    z[str(SEED) + "-tester"][1][5] = 3.0
    return obs, z


def test_role_mapping():
    obs, z = sample()
    d = p.describe(obs, "league", SEED, z)
    assert d["order"] == [2, 0, 3, 4, 5, 1]
    assert d["physical"] == "A"
    assert d["ratings"] == [0.0, 3.0, 2.0, 0.0, 0.0, 0.0]
    assert d["scores"] == [3.0, 0.0, 0.0, 2.0, 0.0, 0.0]
    assert d["tester"]["sector"] == 5
    assert d["tester"]["start_degree"] == 225
    assert d["tester"]["logits"] == [0.0] * 5 + [0.5, 0.0, 0.0]
    for role in ("base", "direct", "supervised"):
        q = p.describe(obs, role, None if role == "base" else SEED, z)
        assert "tester" not in q and q["physical"] == "C"
    for role, seed in (("base", SEED), ("league", None), ("tester", SEED), ("direct", True)):
        with pytest.raises(ValueError):
            p.describe(obs, role, seed, z)


def test_recorded():
    obs, z = sample()
    order = c.rank.ordering(obs)
    edited = dict(obs, options=obs["options"][2:] + obs["options"][:2])
    assert c.rank.ordering(edited) == [(i - 2) % 6 for i in order]
    for view in c.rank.VIEWS:
        raw = {k: [v, v] for k, v in z.items()}
        examples = [obs, edited]
        doc = dict(views={view: c.describe(view, examples, raw)})
        a, b = [p.recorded(examples, doc, raw, view, "league", SEED, i) for i in range(2)]
        assert a["prompts"] == b["prompts"]
        assert a["decision"]["physical"] == "A" and b["decision"]["physical"] == "E"
        assert a["decision"]["tester"] == b["decision"]["tester"]
        tensors = {k: torch.tensor(v) for k, v in raw.items()}
        check = replay.compare(examples, view, tensors, raw, doc["views"][view])
        assert check == dict(decisions=26, logits=624, policies=13, orders_verified=1440)
        tensors["base"][0][0][9] += 1.0
        with pytest.raises(ValueError):
            replay.compare(examples, view, tensors, raw, doc["views"][view])
        doc["views"][view]["choices"][str(SEED) + "-tester"][1] = 0
        with pytest.raises(ValueError):
            p.recorded(examples, doc, raw, view, "league", SEED, 1)
        with pytest.raises(ValueError):
            p.recorded(examples, doc, raw, view, "league", SEED, -1)


def test_path(monkeypatch):
    obs, z = sample()
    expected = p.describe(obs, "league", SEED, z)
    calls = []

    class Model:
        def __init__(self, net, codec):
            self.role = "base"

        def use(self, role):
            calls.append(role)
            self.role = role

        def ratings(self, *args):
            x = torch.zeros(1, 6, 14)
            if self.role in ("league", "base"):
                x[0, :, :2] = torch.tensor(
                    z[self.role if self.role == "base" else str(SEED) + "-league"]
                )[:, :2]
            if self.role in ("tester", "base"):
                x[0, :, 6:] = torch.tensor(
                    z[self.role if self.role == "base" else str(SEED) + "-tester"]
                )[:, -8:]
            return x

    class Batch:
        order = np.array([expected["order"]])

        def __len__(self):
            return 1

    monkeypatch.setattr(p.r, "Player", Model)
    monkeypatch.setattr(p.run, "extract", lambda *args: (SimpleNamespace(take=lambda ix: ()), {}))

    def load(seed, role):
        assert seed == SEED
        return role

    result = p.query(
        None, None, Batch(), obs, "ranked", "league", SEED, load, lambda **kwargs: None
    )
    assert calls == ["tester", "league"] and result == expected
