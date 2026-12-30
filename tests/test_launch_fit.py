"""Compare simultaneous updates with a second implementation and a small exact game."""

import copy
import json

import numpy as np
import pytest
import torch

from nanollm.workshop import launch_audit as audit

r, g = audit.run, audit.game


def test_columns():
    words = ["0" * 16, "3210" * 4, "1013223220020110"]
    cols = r.columns(words)
    z = torch.arange(len(words) * 72, dtype=torch.float32).reshape(-1, 72)
    got = r.legal(z, torch.tensor(cols)).numpy()
    for k, w in enumerate(words):
        assert list(cols[k]) == [j for j in range(64) if str(j % 4) != w[j // 4]]
        for i, value in enumerate(got[k]):
            tooth, digit = g.action(w, i)
            assert value == k * 72 + tooth * 4 + digit
    with pytest.raises(ValueError):
        r.legal(z, torch.tensor(cols[:, :47]))


def test_exact_value_and_gradients():
    rng = np.random.default_rng(3884)
    delta = rng.integers(-4, 6, (5, 48, 8))
    raw = g.payoffs(delta)
    cfg = r.enc.settings()
    variables = [torch.tensor(rng.normal(size=(5, n)), requires_grad=True) for n in [48, 48, 8]]
    z, anchor, q = variables
    out = r.objectives(z, torch.tensor(raw), anchor, q, cfg)
    expected = audit.replay(
        z.detach().numpy(), q.detach().numpy(), raw, anchor.detach().numpy(), cfg
    )
    for name, val in out.items():
        np.testing.assert_allclose(val.detach().numpy(), expected[name], atol=1e-12)
    out["loss"].sum().backward()
    assert q.grad is anchor.grad is None
    first = z.grad.clone()
    out["tester_loss"].sum().backward()
    assert torch.equal(z.grad, first)
    assert q.grad is not None and torch.count_nonzero(q.grad)
    assert anchor.grad is None
    for x, name, j in [(z, "loss", 18), (q, "tester_loss", 4)]:
        vals = [t.detach().numpy().copy() for t in variables]
        v = vals[0 if x is z else 2]
        v[2, j] += 1e-5
        high = audit.replay(vals[0], vals[2], raw, vals[1], cfg)[name][2]
        v[2, j] -= 2e-5
        low = audit.replay(vals[0], vals[2], raw, vals[1], cfg)[name][2]
        assert x.grad[2, j].item() == pytest.approx((high - low) / 2e-5, abs=1e-9)


def test_best_response_direction():
    # The first edit gains two starts, both in condition zero. Its average reward
    # is (7*0.5+0.75)/8. The tester moves away from that easier condition.
    z = torch.zeros((1, 48), requires_grad=True)
    q = torch.zeros((1, 8), requires_grad=True)
    delta = np.zeros((1, 48, 8), dtype=np.int64)
    delta[0, 0, 0] = 2
    out = r.objectives(z, torch.tensor(g.payoffs(delta)), z, q, r.enc.settings())
    assert out["reward"].item() == pytest.approx(4.25 / (48 * 8))
    (out["loss"] + out["tester_loss"]).sum().backward()
    assert z.grad[0, 0] < 0 and torch.all(z.grad[0, 1:] > 0)
    assert q.grad[0, 0] > 0 and torch.all(q.grad[0, 1:] < 0)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.f = torch.nn.Linear(9, 72, bias=False)
        self.f.weight.data.zero_()

    def trained(self):
        return list(self.parameters())

    def forward(self, x, markers):
        assert markers.shape == (len(x), 17)
        return self.f(x[:, :9]) + x[:, 9:]


def test_every_epoch_on_cpu():
    seed = r.SEEDS[0]
    rng = np.random.default_rng(seed)
    n = 32
    names = [g.screen.name(i) for i in range(n)]
    delta = rng.integers(-4, 6, (n, 48, 8))
    targets = delta.sum(2).argmax(1)
    raw = g.payoffs(delta)
    pos = np.broadcast_to(np.arange(17), (n, 17)).copy()
    states = r.fit.States(
        torch.tensor(rng.normal(size=(n, 81)), dtype=torch.float32), torch.tensor(pos)
    )
    cases = r.Games(
        states, torch.tensor(targets), torch.tensor(raw), torch.tensor(r.columns(names))
    )
    agent, base = Toy(), Toy()
    history, trace = {}, {}
    anchor = None
    saved = None
    for phase in r.a.ARMS[:3]:
        if phase != "supervised":
            agent = copy.deepcopy(saved)
        history[phase], logs = r.optimize(
            agent,
            cases,
            seed,
            phase,
            lambda: None,
            anchor=anchor,
            opponent=Toy() if phase == "league" else None,
            base=base,
        )
        trace.update(logs)
        if phase == "supervised":
            args = states.take(slice(None))
            saved = copy.deepcopy(agent)
            anchor = (r.legal(agent(*args), cases.ids) - r.legal(base(*args), cases.ids)).detach()
    assert anchor.count_nonzero() and not base.f.weight.count_nonzero()
    assert base.f.weight.grad is None

    def check():
        return audit.check_trace(targets, raw, seed, history, trace, anchor.numpy(), pos)

    result = check()
    assert result["examples"] == 512 and result["games"] == 384 and result["steps"] == 32
    assert result["max_mean_error"] < 1e-12
    trace["league.epoch0"][0, 96] += 1
    with pytest.raises(ValueError, match="Branches"):
        check()
    assert len(r.source()) >= 10


def test_recorded_fit():
    if not r.FIT.exists():
        pytest.skip("Training pending")
    out = json.loads(r.FIT.read_bytes())
    assert out["version"] == "launch-fit-1"
    assert out["plan"] == r.digest(r.enc.io.PLAN)
    assert out["tokens"] == r.digest(r.enc.TOKENS)
    assert out["training"] == r.digest(r.enc.io.OUT["inputs"])
    assert out["run"]["source"] == r.source()
    assert out["run"]["parameters"] == 331776
    assert out["audit"] == r.digest(r.Path(audit.__file__))
    assert out["checks_code"] == r.digest(r.Path(audit.checks.__file__))
    assert set(out["checks"]) == set(map(str, r.SEEDS))
    for note in out["checks"].values():
        assert note["examples"] == 8192 and note["games"] == 6144
        assert note["steps"] == 512 and note["max_mean_error"] <= 1e-8
