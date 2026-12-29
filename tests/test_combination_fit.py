"""Exercise the permutation between output vocabulary, physical cuts and payoffs."""

import pytest
import torch

from nanollm.workshop import combination_fit as f


def mapping(n):
    return torch.rand(n, 16, 4).argsort(-1)


def test_loss_gradient():
    torch.manual_seed(831)
    n = 10
    z = torch.randn(n, 72, requires_grad=True)
    inv = mapping(n)
    physical = f.unpack(z, inv)
    assert torch.equal(physical[:, 64:], z[:, 64:])
    weights = torch.randn_like(z)
    (physical * weights).sum().backward()
    for i in range(n):
        for j in range(16):
            idx = 4 * j + inv[i, j]
            assert torch.equal(physical[i, 4 * j : 4 * j + 4], z[i, idx])
            assert torch.equal(z.grad[i, idx], weights[i, 4 * j : 4 * j + 4])
    assert torch.equal(z.grad[:, 64:], weights[:, 64:])
    assert torch.equal(z, f.unpack(z, torch.arange(4).expand(n, 16, -1)))
    for bad, perm in [(z.half(), inv), (z[:, :71], inv), (z, inv.int()), (z, inv[:, :15])]:
        with pytest.raises(ValueError):
            f.unpack(bad, perm)


def test_player_ties_and_shuffle(monkeypatch):
    n = 8
    z = torch.zeros(n, 72)
    z[:, 0:3] = 1
    z[:, 4] = 2
    z[:, 64:] = torch.arange(n)[:, None]
    inv = torch.tensor([2, 3, 1, 0]).repeat(n, 16, 1)
    inv[4:, 1] = torch.tensor([2, 0, 1, 3])
    pos = torch.arange(n).unsqueeze(-1).expand(n, 17)
    states = f.States(z, pos, inv)
    seen = []

    def bypass(self, x, positions):
        seen.append(positions[:, 0])
        return x

    monkeypatch.setattr(f.r.Player, "forward", bypass)
    idx = torch.tensor([6, 1, 7, 0, 6])
    results = f.Player.forward(f.Player.__new__(f.Player), *states.take(idx))
    assert torch.equal(seen[0], idx)
    assert torch.equal(results[:, 64], idx)
    digits = results[:, :64].reshape(-1, 16, 4).argmax(-1)
    assert not digits[:, 0].any()
    assert digits[:, 1].tolist() == [1, 3, 1, 3, 1]
    assert not digits[:, 2:].any()


class Trial(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 72, bias=False)
        self.layer.weight.data.zero_()

    def trained(self):
        return list(self.parameters())

    def forward(self, x, context):
        return f.unpack(self.layer(x), context[1])

    def weights(self):
        return self.state_dict()

    def use(self, state):
        self.load_state_dict(state)


def test_physical_trace(tmp_path):
    r = f.r
    torch.manual_seed(133)
    n, seed = 2 * r.enc.settings()["batch"], r.SEEDS[0]
    excluded = {0, 2, 4**16 - 1}
    games = r.Games(
        f.States(torch.randn(n, 4), torch.arange(17).expand(n, -1) + 31, mapping(n)),
        torch.randint(0, 4, (n, 16)),
        torch.randint(0, 10**12, (n, 8, 16, 256)),
        r.game.exclusions(excluded, "cpu"),
    )
    history, trace = {}, {}
    maker, other, base = Trial(), Trial(), Trial()
    anchor = None
    saved = tmp_path / "teacher.safetensors"
    batch = games.states.take(torch.arange(n))
    for role in r.a.ARMS[:3]:
        if role != "supervised":
            r.reload_weights(maker, saved)
        paired = role == "league"
        history[role], pieces = r.optimize(
            maker,
            games,
            seed,
            role,
            lambda: None,
            anchor=anchor,
            opponent=other if paired else None,
            base=base if paired else None,
        )
        trace.update(pieces)
        if role == "supervised":
            r.save(maker.weights(), saved)
            anchor = maker(*batch)[:, :64].reshape(-1, 16, 4).detach()
    assert anchor.any()
    assert torch.equal(trace["direct.epoch0"][: n // 2], trace["league.epoch0"][: n // 2, :64])
    assert trace["league.epoch0"][n // 2 :, 64:].any()

    def replay():
        return f.audit.check_trace(
            games.targets.numpy(),
            games.tiles.numpy(),
            excluded,
            seed,
            history,
            trace,
            anchor.numpy(),
            games.states.lengths.numpy(),
        )

    receipt = replay()
    assert receipt["games"] == n * 12 and receipt["examples"] == n * 16
    # Switch the physical order in a trace while leaving the logged loss untouched.
    trace["league.epoch5"][:, :64] = trace["league.epoch5"][:, :64].roll(1, 1)
    with pytest.raises(ValueError):
        replay()
