"""Score both presentations, including native base logits and one tester."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from nanollm.workshop import exchange_player as p

d = p.db
seed = p.t.SEEDS[0]


def sample():
    key = "7" * 64
    chains = [
        [-1, [0, 1], 220, 100, 9, 735],
        [-1, [0, 2], 0, 231, 10, 48],
        [1, [4, 5], 0, 109, 18, 79],
    ]
    ordered = sorted(chains, key=lambda ch: d.api.order(key, *ch[:2]))
    a, b, c = (ordered.index(ch) for ch in chains)
    row = dict(id="alpha", parent=key, chains=ordered, pairs=[[a, c], [b, c]], screen="++")
    data = {}
    for view in p.t.VIEWS:
        raw = {k: np.zeros((1, d.c.width(k, 3)), np.float32) for k in d.c.PLAYERS}
        raw["base"][0, -8] = 3.0
        raw[f"tester-{seed}"][0, :2] = [3.25, 1.0]
        raw[f"league-{seed}"][0, b if view == "original" else 2 - b] = 4.0
        data[view] = {k: v.tolist() for k, v in raw.items()}
    note, _ = d.c.commit(data, [row], {k: [0] for k in p.t.CONTROLS})
    return [(None, row)], dict(note, ids=["alpha"]), data


def test_recorded():
    cases, note, raw = sample()
    for v in p.t.VIEWS:
        out = p.recorded(cases, note, raw, v, "league", seed)
        answer = out["decision"]
        assert answer["remove"] == [0, 2] and answer["fill"] == [4, 5]
        assert answer["sum"] == 4 and answer["ties"] == 1
        assert answer["tester"]["logits"][:2] == [0.25, 1.0]
        assert answer["tester"]["index"] == answer["action"] == 1
        base = p.recorded(cases, note, raw, v, "base", None)["decision"]
        assert base["ties"] == 2 and base["action"] == 0 and "tester" not in base
    for i in (-1, 1, True, 1.0):
        with pytest.raises(ValueError):
            p.recorded(cases, note, raw, "reverse", "league", seed, i)
    for name, arm in (("tester", "testers"), ("league", "designers")):
        stale = deepcopy(note)
        stale["answers"]["reverse"][arm][f"{name}-{seed}"][0] = 0
        with pytest.raises(ValueError):
            p.recorded(cases, stale, raw, "reverse", "league", seed)


@pytest.mark.parametrize(
    "policy,value",
    [
        ("tester", seed),
        ("base", seed),
        ("direct", None),
        ("league", float(seed)),
        ("supervised", 1),
    ],
)
def test_role(policy, value):
    with pytest.raises(ValueError):
        p.key(policy, value)


def test_scores():
    for values in [[1, 2], [0.1, 0.1], [1.0, np.nan], [np.inf, 1.0], [1.0]]:
        with pytest.raises(ValueError):
            p.values(values, 2)


def test_single(monkeypatch):
    cases, note, raw = sample()

    class Player:
        def __init__(self, net, codec):
            self.name = "base"

        def use(self, name):
            self.name = name

        def __call__(self, hidden, pos, *, attack=False):
            z = raw[view][self.name][0]
            if attack:
                return torch.tensor([z[-8:]])
            return torch.tensor([z[:3] + [0.0] * (p.api.MAX_CHAINS - 3)])

    monkeypatch.setattr(p.r, "Player", Player)

    def load(s, role):
        return f"{role}-{s}"

    states = p.fit.States(torch.ones((1, 2)), torch.ones((1, 192)))
    for view in p.t.VIEWS:
        for role, s in [("base", None), ("supervised", seed), ("league", seed)]:
            out = p.single(None, None, states, cases[0][1], view, role, s, load, lambda **k: None)
            assert dict(index=0, **out) == p.recorded(cases, note, raw, view, role, s)


def test_custom(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop.play_exchange import custom

    path = tmp_path / "valid.json"
    r = sample()[0][0][1]
    path.write_bytes(d.api.canonical(r))
    assert custom(path) == r
    fake = tmp_path / "link"
    fake.symlink_to(path)
    with pytest.raises(ValueError):
        custom(fake)
    for invalid in (
        dict(r, scores=[]),
        dict(r, screen="BD", chains=[], pairs=[]),
        dict(r, parent="x"),
    ):
        path.write_bytes(d.api.canonical(invalid))
        with pytest.raises(ValueError):
            custom(path)


def test_published_orders():
    if not p.p.j.DECISIONS.is_file():
        pytest.skip("Full choices pending")
    note, raw, cases, _ = p.p.locked(p.p.digest(p.p.j.DECISIONS))
    for i in range(len(cases)):
        for role in ("base", *p.t.ARMS[:3]):
            for s in (None,) if role == "base" else p.t.SEEDS:
                for view in p.t.VIEWS:
                    p.recorded(cases, note, raw, view, role, s, i)
