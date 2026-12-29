"""Group alignment, gradient flow, branch independence and CPU receipt checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nanollm.workshop import ranking_fit as r


@pytest.fixture(scope="module")
def tables():
    return r.p.training()


def test_ordered_training(tables):
    order = np.array([r.rank.ordering(o) for o in tables.obs])
    bits = r.aligned(tables, order)
    assert bits.shape == (996, 6, 8) and bits.dtype == np.uint8
    assert np.array_equal(bits[np.arange(996)[:, None], np.argsort(order, axis=1)], tables.labels)
    assert np.array_equal(r.audit.units(bits).max(1), r.audit.units(tables.labels).max(1))
    for bad in [order[:3], order[:, ::-1], order.astype(float)]:
        with pytest.raises(ValueError, match="permutation"):
            r.aligned(tables, bad)
    assert r.digest(r.k.PLAN) == r.MENUS
    assert r.k.read(r.k.a.FIT)["run"]["games"] == tables.pin


def test_same_controls(tables):
    a, b = r.controls(tables)
    assert a.weights.tolist() == r.k.read(r.k.a.FIT)["ridge"]
    assert len(a.weights) == 26 and len(b.weights) == 34
    for o in tables.obs[:12]:
        assert a.predict(o)["ridge"] in range(6)
        assert b.predict(o) in range(6)
    with pytest.raises(ValueError, match="control"):
        r.controls(SimpleNamespace(obs=tables.obs[:12], labels=tables.labels[:12], pin=tables.pin))


def test_combine():
    x = torch.arange(2 * 6 * 14, dtype=torch.float32).reshape(2, 6, 14).requires_grad_()
    z = r.combine(x)
    assert z.shape == (2, 14)
    torch.testing.assert_close(z[:, :6], torch.full((2, 6), -1.0))
    torch.testing.assert_close(z[:, 6:], (x[:, 0, 6:] + x[:, 5, 6:]) / 2)
    z[:, 1].sum().backward(retain_graph=True)
    want = torch.zeros_like(x)
    want[:, 1, 0] = 1
    want[:, 1, 1] = -1
    torch.testing.assert_close(x.grad, want)
    x.grad.zero_()
    z[:, 9].sum().backward()
    want.zero_()
    want[:, :, 9] = 1 / 6
    torch.testing.assert_close(x.grad, want)
    for bad in (x.double(), x[:, 1:], x[:, :, 1:], x[0]):
        with pytest.raises(ValueError):
            r.combine(bad)


def test_flatten(monkeypatch):
    monkeypatch.setattr(r.fit.Player, "forward", lambda self, x, n: x[torch.arange(len(x)), n - 1])
    model = object.__new__(r.Player)
    x = torch.arange(4 * 6 * 3 * 14, dtype=torch.float32).reshape(4, 6, 3, 14)
    n = torch.arange(24).reshape(4, 6) % 3 + 1
    raw = model.ratings(x, n)
    for i in range(len(x)):
        for j in range(6):
            assert torch.equal(raw[i, j], x[i, j, n[i, j] - 1])
    torch.testing.assert_close(model.forward(x, n), r.combine(raw))
    for h, counts in [(x, n.flatten()), (x[:, 1:], n[:, 1:]), (x[0], n[0])]:
        with pytest.raises(ValueError, match="grouped"):
            model.forward(h, counts)


class Example(torch.nn.Module):
    def __init__(self, net=None, codec=None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(7, 14))

    def forward(self, x, n):
        assert n.shape == x.shape[:2]
        return r.combine(x @ self.w)

    def trained(self):
        return [self.w]

    def weights(self):
        return dict(w=self.w.detach().clone())

    @torch.no_grad()
    def use(self, values):
        self.w.copy_(values["w"])


def test_one_fit(monkeypatch, tmp_path):
    """A tiny linear substitute exercises all real optimizer and trace paths."""
    monkeypatch.setattr(r, "Player", Example)
    monkeypatch.setattr(r.audit.drive_package, "shapes", lambda: {"w": (7, 14)})
    monkeypatch.setattr(r.fit, "PARAMETERS", 7 * 14)
    seed = r.seeds()[0]
    monkeypatch.setattr(r, "seeds", lambda: (seed,))
    rng = np.random.default_rng(412)
    n = 39
    x = torch.from_numpy(rng.normal(size=(n, 6, 7)).astype(np.float32))
    lengths = torch.tensor(rng.integers(150, 199, (n, 6)))
    states = r.fit.States(x, lengths)
    bits = rng.integers(0, 2, (n, 6, 8), dtype=np.uint8)
    bits[3] = 1
    plan = dict(training="test", prefix_plan={"mode": "mini"})
    info = {
        **r.enc.expected(plan["prefix_plan"]),
        "chunks": [dict(activations="frozen", menus=[0, n])],
    }
    args = (tmp_path, None, None, states, bits, seed, lambda: None, Example(), "test", r.key(info))
    item = r.one_seed(*args)
    assert item == r.one_seed(*args)
    assert len(set(item["files"].values())) == 6
    data = (None, r.enc.Groups(None, lengths, np.zeros((n, 6)), {}), bits, plan)
    base = tmp_path / "base.safetensors"
    r.save(dict(base=torch.zeros(n, 14)), base)
    run = dict(**plan, base=r.digest(base), seeds={str(seed): item}, prefix=info, parameters=98)
    r.atomic_json(tmp_path / "plan.json", plan)
    r.atomic_json(tmp_path / "fit.json", run)
    checked = r.check_run(tmp_path, data)
    assert checked["checks"][str(seed)]["games"] == 39 * 12
    assert checked["checks"][str(seed)]["examples"] == 38 * 4 + 39 * 12
    assert checked["training_metrics"]["base"]["frequency"] == [39, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="objective|batch"):
        r.check_run(tmp_path, (None, data[1], 1 - bits, plan))
    (tmp_path / str(seed) / "trace.safetensors").write_bytes(b"broken")
    with pytest.raises(ValueError, match="trace"):
        r.one_seed(*args)
