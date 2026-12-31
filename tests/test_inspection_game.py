"""Autodiff must agree with a separate CPU derivative for each player and regime."""

from types import SimpleNamespace

import numpy as np
import pytest

from atompile import inspection_fit as a

torch = pytest.importorskip("torch")

from nanollm.workshop import inspection_game as g  # noqa: E402


def sample():
    rng = np.random.default_rng(93)
    obs = rng.integers(0, 3, (4, 128), dtype=np.uint8)
    obs[0] = 0
    obs[0, 1] = 1
    loss = (rng.random((4, 48, 128)) < 0.06) & (obs[:, None] > 0)
    gain = (rng.random(loss.shape) < 0.04) & (obs[:, None] == 0)
    loss[2] = gain[2] = False
    strict, target = a.dev.teaching(loss, gain)
    prior = a.p.r.quantize(rng.normal(size=(4, 48)))
    hazard = a.p.r.quantize(rng.uniform(-13, 0, size=loss.shape))
    board = SimpleNamespace(
        observed=obs, lost=loss, strict=strict, targets=target, designer=prior, tester=hazard
    )
    samples = rng.normal(size=(4, 4, a.COLS)).astype(np.float32)
    return board, samples, a.p.settings()["optimizer"]


@pytest.mark.parametrize("phase", a.p.PHASES)
def test_independent_score_derivatives(phase):
    board, (raw, frozen, anchor, neutral), cfg = sample()
    ref = None if phase == "supervised" else (anchor, neutral)
    cpu, grads = a.replay(board, np.arange(4), raw, frozen, cfg, phase, anchors=ref)
    z = torch.tensor(raw, requires_grad=True)
    base = torch.tensor(frozen)
    args = (
        None
        if ref is None
        else tuple(torch.tensor(row, requires_grad=(i == 0)) for i, row in enumerate(ref))
    )
    bank = g.tensors(board, "cpu").take(torch.arange(4))
    terms = g.objectives(z, base, bank, cfg, phase, anchors=args)
    gd = torch.autograd.grad(terms[:, 0].mean(), z, retain_graph=True)[0]
    gq = torch.autograd.grad(terms[:, 1].mean(), z, retain_graph=True)[0]
    assert not torch.count_nonzero(gd[:, 48:])
    assert not torch.count_nonzero(gq[:, :48])
    assert not torch.count_nonzero(gq[0])
    assert not torch.count_nonzero(gq[:, 48:][~bank.valid])
    terms[:, :2].mean(0).sum().backward()
    if args is not None:
        assert args[0].grad is None
    else:
        assert terms[2, :2].tolist() == [0.0, 0.0]
    np.testing.assert_allclose(terms.detach().numpy(), cpu, atol=2e-14, rtol=0)
    np.testing.assert_allclose(z.grad.numpy(), grads, atol=1.0e-10, rtol=0)


def test_control_really_freezes_both_players():
    board, (raw, frozen, anchor, neutral), cfg = sample()
    z = torch.tensor(raw)
    base = torch.tensor(frozen)
    args = (torch.tensor(anchor), torch.tensor(neutral))
    bank = g.tensors(board, "cpu")

    def values(d, phase):
        return g.objectives(d, base, bank, cfg, phase, anchors=args)

    left = z.clone()
    left[:, :48] = base[:, :48]
    right = z.clone()
    right[:, 48:] = base[:, 48:]
    assert torch.equal(values(z, "fixed")[:, 0], values(right, "fixed")[:, 0])
    assert torch.equal(values(z, "fixed")[:, 1], values(left, "fixed")[:, 1])
    assert not torch.equal(values(z, "league")[:, 0], values(right, "league")[:, 0])
    assert not torch.equal(values(z, "league")[:, 1], values(left, "league")[:, 1])
