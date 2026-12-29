"""Test query selection and a complete three-branch fit on synthetic logits."""

import numpy as np
import pytest
import torch

from nanollm.workshop import pattern_fit as r


def test_select_digit_rows():
    z = torch.arange(2 * 17 * 14, dtype=torch.float32).reshape(2, 17, 14).requires_grad_()
    scores = r.combine(z)
    assert scores.shape == (2, 72)
    for tooth in range(16):
        torch.testing.assert_close(scores[:, 4 * tooth : 4 * tooth + 4], z[:, tooth, 6:10])
    torch.testing.assert_close(scores[:, 64:], z[:, 16, 6:])
    scores.sum().backward()
    assert int(z.grad.sum()) == 144
    assert not z.grad[:, :, :6].any()
    assert not z.grad[:, :16, 10:].any()
    for other in (z.double(), z[:, :16], z[:, :, :13]):
        with pytest.raises(ValueError):
            r.combine(other)


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 72, bias=False)
        self.linear.weight.data.zero_()

    def forward(self, x, positions):
        return self.linear(x)

    def trained(self):
        return list(self.parameters())

    def weights(self):
        return self.state_dict()

    def use(self, state):
        self.load_state_dict(state)


def test_fork_and_training_trace(tmp_path):
    from nanollm.workshop import pattern_audit as check

    cfg = r.enc.settings()
    n = 2 * cfg["batch"]
    seed = r.SEEDS[0]
    blocked = {0, 1, 4**16 - 1}
    torch.manual_seed(123)
    inputs = r.Games(
        r.fit.States(torch.randn(n, 4), torch.arange(17).expand(n, -1) + 21),
        torch.randint(0, 4, (n, 16)),
        torch.randint(0, 10**12, (n, 8, 16, 256)),
        r.game.exclusions(blocked, "cpu"),
    )
    agent, other, neutral = Fake(), Fake(), Fake()
    history, trace = {}, {}
    path = tmp_path / "initial.safetensors"
    anchor = None
    count = []
    for role in r.a.ARMS[:3]:
        if role != "supervised":
            r.reload_weights(agent, path)
        duel = role == "league"
        history[role], pieces = r.optimize(
            agent,
            inputs,
            seed,
            role,
            lambda: count.append(1),
            anchor=anchor,
            opponent=other if duel else None,
            base=neutral if duel else None,
        )
        trace.update(pieces)
        if role == "supervised":
            r.save(agent.weights(), path)
            anchor = agent(inputs.states.x, None)[:, :64].detach().reshape(n, 16, 4)
            assert anchor.any()
    zbase = neutral(inputs.states.x, None)
    assert not zbase.any() and other(inputs.states.x, None)[:, 64:].any()
    assert len(count) == 32
    assert torch.equal(trace["direct.epoch0"][:16], trace["league.epoch0"][:16, :64])
    assert not trace["league.epoch0"][:16, 64:].any()
    assert trace["league.epoch0"][16:, 64:72].any()
    assert not torch.equal(trace["league.epoch5"][:, :64], trace["direct.epoch5"])

    def replay():
        return check.check_trace(
            inputs.targets.numpy(),
            inputs.tiles.numpy(),
            blocked,
            seed,
            history,
            trace,
            anchor.numpy(),
            inputs.states.lengths.numpy(),
        )

    receipt = replay()
    assert receipt["examples"] == n * 16 and receipt["games"] == n * 12
    assert receipt["steps"] == 32 and receipt["max_mean_error"] < 1e-10
    for name, idx in [
        ("league.epoch0", 64),
        ("league.epoch0", 2),
        ("league.epoch5", 64),
        ("supervised.epoch1", 0),
    ]:
        row = trace[name]
        before = row.clone()
        row[0, idx] += 1
        with pytest.raises(ValueError):
            replay()
        row.copy_(before)
    history["direct"][0]["tokens"] += 1
    with pytest.raises(ValueError, match="counts"):
        replay()
    with pytest.raises(ValueError):
        r.optimize(agent, inputs, seed, "league", lambda: None)
    assert np.isfinite(history["league"][-1]["tester_loss"])
