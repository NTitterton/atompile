"""Check inference ordering and the decision invariant from a separate decoder."""

import importlib
from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
p = importlib.import_module("nanollm.workshop.reply_players")
m = p.moves


def test_prompt_and_factors(monkeypatch):
    calls = []

    class Player:
        def __init__(self, net, codec):
            self.role = "base"

        def use(self, pair):
            self.role = pair

    def score(net, player, states, check):
        calls.append(player.role)
        return torch.full((len(states), 440), float(len(calls))), None

    monkeypatch.setattr(p.f, "Player", Player)
    monkeypatch.setattr(p.fit, "score", score)
    monkeypatch.setattr(m, "N", 2)
    raw = p.play(
        None,
        None,
        [2, 3],
        lambda **kw: None,
        lambda s, r: ("s", s, r),
        lambda s, r: ("new", s, r),
        "plain",
    )
    assert set(raw) == set(m.columns("plain"))
    assert calls == [
        "base",
        *(
            (("s" if r == "supervised" else "new"), s, r)
            for s in m.SEEDS
            for r in ("supervised", *m.ROLES)
        ),
    ]
    assert raw["base"].shape == (2, 440)
    assert all(x.shape == (2, 432) for k, x in raw.items() if k != "base")
    assert (raw[m.key("plain", m.SEEDS[-1], "floor")] == 10).all()


def test_same_prefix_and_software():
    note = dict(plan=3, torch="same", cuda="same", sha256="exact", seconds=2.0)
    p.compare_prefix(note, {**note, "seconds": 21.0})
    for k in ("sha256", "torch", "cuda", "plan"):
        with pytest.raises(ValueError):
            p.compare_prefix({**note, k: "other"}, note)


def test_both_decoders():
    obs = [m.g.q.Feedback("0" * 16, 2, np.zeros((16, 4, 8), np.int64))] * 3
    train = m.g.game.requests("train")
    lib = train, ["0" * 16] * len(train), np.broadcast_to(np.int64(0), (len(train), 432, 8))
    rng = np.random.default_rng(91)
    requests = m.ref.api.REQUESTS[:3]
    blocked = p.b.t.excluded()
    full = {
        v: {k: rng.standard_normal((3, width), np.float32) for k, width in m.ref.columns(v).items()}
        for v in m.MODES
    }
    ref = m.ref.decode(full, obs, blocked, lib, requests=requests)
    raw = {
        v: {
            k: full[v][k] if k in full[v] else rng.standard_normal((3, width), np.float32)
            for k, width in m.columns(v).items()
        }
        for v in m.MODES
    }
    picks = m.decode(raw, ref, obs, blocked, lib, requests=requests)
    p.cross_check(raw, obs, picks)
    bad = deepcopy(picks)
    actions = bad["actions"][m.DESIGNERS[0]]
    actions[2] = (actions[2] + 1) % m.W
    with pytest.raises(ValueError, match="disagrees"):
        p.cross_check(raw, obs, bad)


def test_released_decisions():
    if not p.PICKS.exists():
        pytest.skip("Awaiting paired predictions")
    data, earlier, obs = p.locked(p.digest(p.PICKS))
    assert len(obs) == 960 and earlier["questions"] == 960
    assert data["picks"]["logits"] == 8_309_760
