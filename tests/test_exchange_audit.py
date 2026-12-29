"""Check accumulation, simultaneous updates, restored branches and fresh audit."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nanollm.workshop import exchange_audit as audit

r = audit.run


class Scores(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, r.WIDTH + 8, bias=False)
        self.linear.weight.data.zero_()

    def forward(self, x, pos, *, attack=False):
        values = self.linear(x)
        if attack:
            return values[:, -8:]
        return values[:, : r.WIDTH].masked_fill(pos[:, : r.WIDTH] == 0, 0)

    def trained(self):
        return list(self.parameters())

    def weights(self):
        return self.state_dict()

    def use(self, other):
        self.load_state_dict(other)


def scenario():
    raw = [
        [-1, [4, 5], 340, 200, 3, 182],
        [1, [7, 8], 25, 147, 33, 1034],
        [1, [17, 18], 165, 168, 34, 812],
    ]
    key = "2" * 64
    chains = sorted(raw, key=lambda c: r.api.order(key, *c[:2]))
    i, j, k = [chains.index(c) for c in raw]
    return dict(id="test", parent=key, pairs=[[i, j], [i, k]], chains=chains, screen="++")


def test_selected_queries(monkeypatch):
    sizes = []

    def suffix(layer, rotary, x, pos):
        sizes.append(pos.shape[1])
        return pos[..., None].expand(-1, -1, 14).float()

    def readout(z):
        return z * torch.arange(1, 15, dtype=torch.float32)

    fake = SimpleNamespace(layer=None, rotary=None, score=readout)
    monkeypatch.setattr(r.fit.fit.head, "suffix", suffix)
    pos = torch.zeros((2, 192), dtype=torch.long)
    pos[:, :3] = torch.tensor([9, 19, 29])
    pos[:, -1] = 32
    x = torch.zeros((2, 10))
    z = r.Player.forward(fake, x, pos)
    assert torch.equal(z, -pos[:, :-1].float())
    q = r.Player.forward(fake, x, pos, attack=True)
    assert q.shape == (2, 8) and torch.equal(q[0], torch.arange(7, 15) * 32)
    assert sizes == [191, 1]
    with pytest.raises(ValueError):
        r.Player.forward(fake, x, pos[:, :2])


def test_uneven_batches(tmp_path):
    torch.manual_seed(55)
    rng = np.random.default_rng(163)
    n = 22
    rows = [scenario() for _ in range(n)]
    raw = [rng.integers(-1200, 5201, size=(2, 16), dtype=np.int64) for _ in range(n)]
    for k, m in enumerate(raw):
        m[0, 0] = -2000
        if k < 3:
            m[1] = m[0]
    packed = r.game.pack(rows, raw, "cpu")
    assert len(packed.active) == n - 3
    pos = torch.zeros((n, 192), dtype=torch.long)
    pos[:, :3] = torch.tensor([153, 159, 165])
    pos[:, -1] = 168
    features = torch.randn(n, 3)
    states = r.fit.States(features, pos)
    cases = r.Cases(states, packed)
    model, tester, base = Scores(), Scores(), Scores()
    counts = []
    h, z = {}, {}
    anchor = None
    seed = r.SEEDS[0]
    path = tmp_path / "start.safetensors"
    for role in r.t.ARMS[:3]:
        if role != "supervised":
            r.reload_weights(model, path)
        duel = role == "league"
        h[role], s = r.optimize(
            model,
            cases,
            seed,
            role,
            lambda: counts.append(1),
            anchor=anchor,
            opponent=tester if duel else None,
            base=base if duel else None,
        )
        z.update(s)
        if role == "supervised":
            r.save(model.weights(), path)
            anchor = r.score(model, states, lambda: None, role=role, chunk=4)
    assert len(counts) == 4 * 5 + 12 * 6
    assert z["supervised.epoch0"].shape == (19, r.WIDTH)
    assert z["league.epoch0"].shape == (22, r.WIDTH + 16)
    assert torch.equal(z["league.epoch0"][:16, : r.WIDTH], z["direct.epoch0"][:16])
    assert not z["league.epoch0"][:16, r.WIDTH :].any()
    assert z["league.epoch0"][16:, r.WIDTH : r.WIDTH + 8].any()
    assert not torch.allclose(
        z["league.epoch5"][:, : r.WIDTH], z["direct.epoch5"], atol=1e-9, rtol=1e-8
    )

    def replay():
        return audit.check_trace(rows, raw, seed, h, z, anchor.numpy(), pos.numpy())

    note = replay()
    assert note["supervised_population"] == 19 and note["steps"] == 32
    assert note["examples"] == 340 and note["games"] == 264
    assert note["max_mean_error"] < 1e-11
    assert r.score(base, states, lambda: None, role="base", chunk=1).shape == (n, r.WIDTH + 8)
    for name, idx in (
        ("direct.epoch2", 5),
        ("league.epoch0", r.WIDTH),
        ("supervised.epoch1", rows[0]["pairs"][0][1]),
        ("league.epoch4", r.WIDTH + 3),
    ):
        before = z[name][0, idx].clone()
        z[name][0, idx] += 2
        with pytest.raises(ValueError):
            replay()
        z[name][0, idx] = before
    h["league"][-1]["examples"] += 1
    with pytest.raises(ValueError):
        replay()
    with pytest.raises(ValueError):
        r.optimize(model, cases, seed, "direct", lambda: None)


def test_armed_and_complete():
    assert r.source()[r.__name__] == r.digest(r.Path(r.__file__))
    assert r.enc.settings()["batch"] == 16 and r.enc.CHUNK == 4
    if not r.FIT.is_file():
        pytest.skip("Pending fit")
    note = r.fit.read(r.FIT)
    assert note["version"] == "exchange-fit-1"
    assert note["run"]["source"] == r.source()
    assert note["protocol"] == r.api.SPEC
    assert note["audit"] == r.digest(r.Path(audit.__file__))
    assert note["training"] == r.digest(r.jobs.REPORTS["train"])
    assert note["tokens"] == r.digest(r.enc.RECEIPT)
    assert set(note["training_metrics"]) == set(r.t.DESIGNERS + r.t.TESTERS)
    for seed in r.SEEDS:
        receipt = note["checks"][str(seed)]
        assert receipt["max_mean_error"] <= 1e-9
        assert receipt["games"] == note["rows"] * 12
