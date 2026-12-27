"""Independent tensor calculation for the CPU memory optimization."""

import numpy as np
import pytest
import torch

from nanollm.neural_contract import Environment


@pytest.mark.parametrize("n,width,channels", [(1, 1, 1), (17, 23, 8), (101, 57, 16)])
def test_sparse_value_and_both_adjoints(n, width, channels):
    rng = np.random.default_rng(915 + width)

    def variable(*shape):
        return torch.tensor(rng.normal(size=shape), dtype=torch.float32, requires_grad=True)

    a = variable(n, 16, channels).transpose(-2, -1)
    edges = torch.from_numpy(rng.integers(0, n, (n, width)))
    g = variable(n, width, 4, 16).transpose(-2, -1)
    direction = variable(n, channels, 4, 16).transpose(-2, -1)
    estimate = Environment.apply(a, g, edges)
    reference = (a[edges].unsqueeze(-1) * g.unsqueeze(2)).sum(1)
    da, dg = torch.autograd.grad(estimate, (a, g), direction)
    target_a, target_g = torch.autograd.grad(reference, (a, g), direction)
    for value, target in ((estimate, reference), (da, target_a), (dg, target_g)):
        torch.testing.assert_close(value, target, atol=4e-5, rtol=2e-5)


@pytest.mark.parametrize("index,dtype", [(-1, torch.int32), (2, torch.int32), (2**32, torch.int64)])
def test_invalid_neighbors(index, dtype):
    a = torch.zeros(2, 4, 16)
    g = torch.ones(2, 1, 16, 4)
    adj = torch.tensor([[0], [index]], dtype=dtype)
    with pytest.raises(ValueError, match="neighbor matrix"):
        Environment.apply(a, g, adj)


def test_bad_shapes():
    a = torch.ones(2, 4, 16)
    g = torch.ones(2, 1, 16, 4)
    adj = torch.zeros(2, 1, dtype=torch.int32)
    for args in (
        (a, g, adj.float()),
        (a.half(), g, adj),
        (a, g[:, :, :4], adj),
        (a, g, adj[:1]),
        (a[:1], g, adj),
        (a, g[..., 0], adj),
    ):
        with pytest.raises(ValueError, match="geometry"):
            Environment.apply(*args)


def test_charge_update_precision_is_scoped_to_the_calculator(monkeypatch):
    from types import SimpleNamespace

    from nanollm import neural_contract as contract

    monkeypatch.setattr(contract.importlib.metadata, "version", lambda _: "0.2.6")

    class Sum:
        def _update_q(self, data, x, delta_q):
            data["charges"] = x.sum().reshape(1)
            data["a"] = x
            return data

    m = Sum()
    m.conv_a = SimpleNamespace()
    calc = SimpleNamespace(model=m, device="cpu")
    x = torch.tensor([1e8, 1.0, -1e8], requires_grad=True)
    assert m._update_q({}, x, True)["charges"].item() == 0.0
    with pytest.raises(RuntimeError, match="test"), contract.bounded(calc):
        q = m._update_q({}, x, True)["charges"]
        assert q.dtype == torch.float32 and q.item() == 1.0
        assert torch.autograd.grad(q, x)[0].tolist() == [1.0, 1.0, 1.0]
        with pytest.raises(ValueError, match="unmodified"), contract.bounded(calc):
            pytest.fail("Nested context")
        raise RuntimeError("test")
    assert "_update_q" not in vars(m)
    assert "forward" not in vars(m.conv_a)
    assert m._update_q({}, x, True)["charges"].item() == 0.0
