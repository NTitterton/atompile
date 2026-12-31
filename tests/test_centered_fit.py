"""Check that each common offset has vanishing gradient during designer training."""

import copy
import inspect
import json

import numpy as np
import pytest
import torch

from nanollm.workshop import centered_loss as audit

r, g = audit.run, audit.game


def test_soft_loss_and_gradients():
    rng = np.random.default_rng(9678)
    z = rng.normal(size=(6, 48)).astype(np.float32)
    prior = rng.integers(-300000000, 300000000, size=z.shape, dtype=np.int64)
    gain = rng.integers(0, 9, size=z.shape, dtype=np.int64)
    gain[0] = 0
    gain[1, 0] = 128
    raw = torch.tensor(z, requires_grad=True)
    pred = r.adjusted(raw, torch.tensor(prior))
    out = r.supervise(pred, torch.tensor(gain))
    actual = pred.detach().numpy()
    np.testing.assert_allclose(
        actual, audit.corrected(z.astype(float), prior), atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        out.detach().numpy(), audit.cross_entropy(gain, actual), atol=1e-12, rtol=1e-12
    )
    out.sum().backward()
    expected = (np.exp(r.a.logp(actual)) - np.exp(r.a.logp(gain.astype(float)))) * (
        1 - np.tanh(z.astype(float) - z.astype(float).mean(1, keepdims=True)) ** 2
    )
    expected -= expected.mean(1, keepdims=True)
    np.testing.assert_allclose(raw.grad.sum(1).numpy(), 0, atol=1e-6)
    np.testing.assert_allclose(raw.grad.numpy(), expected, atol=1e-7, rtol=1e-7)
    with pytest.raises(ValueError):
        r.adjusted(raw.double(), torch.tensor(prior))
    with pytest.raises(ValueError):
        r.supervise(pred, torch.tensor(gain[:, 1:]))


def test_row_offset():
    x = torch.arange(48, dtype=torch.float32).repeat(2, 1) / 8
    p = torch.zeros_like(x, dtype=torch.long)
    shifted = x + torch.tensor([9, -5], dtype=x.dtype).reshape(-1, 1)
    assert torch.equal(r.adjusted(x, p), r.adjusted(shifted, p))
    assert not torch.equal(r.earlier.adjusted(x, p), r.earlier.adjusted(shifted, p))
    for k in ("train", "one_seed", "optimize", "confirm"):
        assert inspect.getsource(getattr(r, k)) == inspect.getsource(getattr(r.earlier, k))
    assert inspect.getsource(audit.check_trace) == inspect.getsource(audit.previous.check_trace)
    assert r.supervise is r.earlier.supervise
    assert r.settings()["train"] == 512


def test_one_pass_bound():
    p = np.zeros((2, 48), dtype=np.int64)
    p[0, 0] = r.s.model.SCALE + 1
    p[1, 0] = r.s.model.SCALE - 1
    scores = np.zeros((2, 48), dtype=np.float32)
    scores[:, 0] = -100
    scores[:, 2] = 100
    with pytest.raises(ValueError):
        audit.corrected(scores, p)
    for z in (
        audit.corrected(scores.astype(float), p),
        r.adjusted(torch.tensor(scores), torch.tensor(p)).numpy(),
    ):
        assert list(z.argmax(1)) == [0, 2]
        assert np.max(np.abs(z - 2 * p / r.s.model.SCALE)) <= 1 + 1e-14
    with pytest.raises(ValueError, match="overturned"):
        audit.metrics(scores, None, None, p, None)


def test_simultaneous_gradient_paths():
    rng = np.random.default_rng(15753)
    shift = torch.randn(3, 48, dtype=torch.float32, requires_grad=True)
    prior = torch.tensor(rng.integers(-100000000, 100000000, size=(3, 48)))
    z = r.adjusted(shift, prior)
    anchor = torch.randn(3, 48, dtype=torch.float64, requires_grad=True)
    q = torch.randn(3, 8, requires_grad=True)
    raw = g.payoffs(rng.integers(-4, 7, size=(3, 48, 8)))
    cfg = r.enc.settings()
    terms = r.original.objectives(z, torch.tensor(raw), anchor, q, cfg)
    independent = audit.replay(
        z.detach().numpy(), q.detach().double().numpy(), raw, anchor.detach().numpy(), cfg
    )
    for name, value in terms.items():
        np.testing.assert_allclose(value.detach().numpy(), independent[name], atol=1e-12)
    terms["loss"].mean().backward()
    assert q.grad is anchor.grad is None
    first = shift.grad.clone()
    terms["tester_loss"].mean().backward()
    assert first.count_nonzero() > 0 and torch.equal(shift.grad, first)
    assert q.grad.count_nonzero() > 0 and anchor.grad is None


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
    targets = np.maximum(0, delta.sum(2))
    prior = rng.integers(-200000000, 200000000, size=(n, 48), dtype=np.int64)
    raw = g.payoffs(delta)
    pos = np.broadcast_to(np.arange(17), (n, 17)).copy()
    states = r.fit.States(
        torch.tensor(rng.normal(size=(n, 81)), dtype=torch.float32), torch.tensor(pos)
    )
    cases = r.Games(
        states,
        torch.tensor(targets),
        torch.tensor(raw),
        torch.tensor(r.original.columns(names)),
        torch.tensor(prior),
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
            anchor = r.adjusted(
                r.legal(agent(*args), cases.ids) - r.legal(base(*args), cases.ids), cases.prior
            ).detach()
    assert anchor.count_nonzero() and not base.f.weight.count_nonzero()
    assert base.f.weight.grad is None

    def check():
        return audit.check_trace(targets, prior, raw, seed, history, trace, anchor.numpy(), pos)

    result = check()
    assert result["examples"] == 512 and result["games"] == 384 and result["steps"] == 32
    assert result["max_mean_error"] < 1e-12
    prior[0, 3] += 1000000000
    with pytest.raises(ValueError):
        check()
    prior[0, 3] -= 1000000000
    trace["league.epoch0"][0, 96] += 1
    with pytest.raises(ValueError, match="Branches"):
        check()
    assert len(r.source()) >= 10


def test_recorded_fit():
    if not r.FIT.exists():
        pytest.skip("Training pending")
    out = json.loads(r.FIT.read_bytes())
    assert out["version"] == "centered-fit-1"
    orig = json.loads(r.earlier.FIT.read_bytes())
    assert out["rules"] == r.s.PIN and out["study"] == r.PIN
    assert out["previous_fit"] == r.digest(r.earlier.FIT)
    assert out["previous_check"] == r.digest(r.Path(audit.previous.__file__))
    audit.same_start(out["run"], orig["run"])
    probe = copy.deepcopy(out["run"])
    probe["seeds"][str(r.SEEDS[0])]["history"]["league"][2]["order"] = "0" * 64
    with pytest.raises(ValueError):
        audit.same_start(probe, orig["run"])
    assert out["development"] == r.digest(r.s.DEV)
    assert out["training_metrics"]["neighbors"]["retained"] == 1833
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
