import numpy as np
import pytest

from atompile import sign_review as cpu

torch = pytest.importorskip("torch")
from nanollm.workshop import sign_game as g  # noqa: E402


@pytest.mark.parametrize("phase", cpu.p.STAGES)
def test_independent_metrics_and_gradients(phase):
    rng = np.random.default_rng(9383)
    cfg = cpu.p.settings()["optimizer"]
    batch = cpu.p.GROUP
    bank = cpu.lessons(cpu.p.build()["training"])
    idx = rng.permutation(len(bank.y))[:batch]
    raw, initial, ref, neutral = rng.normal(size=(4, batch, cpu.COLS)).astype(np.float32)
    anchor = None if phase == "supervised" else (ref, neutral)
    metrics, derivative = cpu.replay(bank, idx, raw, initial, cfg, phase, anchors=anchor)
    z = torch.tensor(raw, requires_grad=True)
    base = torch.tensor(initial)
    table = g.tensors(bank, "cpu").take(torch.tensor(idx))
    choices = None if anchor is None else tuple(torch.tensor(q) for q in anchor)
    result = g.objectives(z, base, table, cfg, phase, anchors=choices)
    np.testing.assert_allclose(result.detach().numpy(), metrics, atol=1e-12, rtol=0)
    grad = torch.autograd.grad(result[:, 0].mean(), z, retain_graph=True)[0]
    assert torch.count_nonzero(grad[:, 16:]).item() == 0
    grad = torch.autograd.grad(result[:, 1].mean(), z, retain_graph=True)[0]
    assert torch.count_nonzero(grad[:, :16]).item() == 0
    result[:, :2].mean(0).sum().backward()
    np.testing.assert_allclose(z.grad.numpy(), derivative, atol=1e-9, rtol=0)
    np.testing.assert_allclose(z.grad.numpy().reshape(batch, 16, 2).sum(-1), 0)
    if phase == "league":
        np.testing.assert_allclose(metrics[:, 3], metrics[:, 4], atol=1e-12)


def test_no_base_gradients_or_unregistered_step():
    x = torch.zeros((2, 32), requires_grad=True)
    bank = g.Bank(
        torch.zeros((2, 8), dtype=torch.float64), torch.zeros((2, 8), dtype=torch.float64)
    )
    with pytest.raises(ValueError):
        g.logits(x, x, bank)
    with pytest.raises(ValueError):
        g.objectives(x, x.detach(), bank, {}, "league")
    with pytest.raises(ValueError):
        g.objectives(x, x.detach(), bank, {}, "supervised", anchors=(x, x))
