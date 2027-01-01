"""Verify exact categorical rewards, gradients and the frozen-opponent control."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nanollm.workshop import brake_game as g  # noqa: E402

c = g.cpu
p = g.p


def data(n):
    rng = np.random.default_rng(119)
    bank = rng.integers(0, 8_000_001, (n, 16, 16), np.int64)

    def raw():
        return rng.standard_normal((n, 64), dtype=np.float32)

    neutral = raw()
    neutral[:, 32:] = neutral[:, :32]
    return bank, raw(), neutral, (raw(), neutral.copy())


@pytest.mark.parametrize("phase", p.STAGES)
@pytest.mark.parametrize("n", [1, 8, 16])
def test_independent_values_and_gradients(phase, n):
    cfg = p.hyperparameters(p.settings())
    bank, z, base, anchor = data(n)
    ref = None if phase == "supervised" else anchor
    expected, grad = c.replay(bank, list(range(n)), z, base, cfg, phase, anchors=ref)
    inp = torch.tensor(z, requires_grad=True)
    params = None if ref is None else tuple(torch.tensor(v) for v in ref)
    actual = g.objectives(
        inp, torch.from_numpy(base), g.tensors(bank, "cpu"), cfg, phase, anchors=params
    )
    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=0, atol=4e-14)
    a, b = actual[:, :2].mean(0).unbind()
    ga = torch.autograd.grad(a, inp, retain_graph=True)[0]
    gb = torch.autograd.grad(b, inp, retain_graph=True)[0]
    assert not ga[:, 32:].count_nonzero() and not gb[:, :32].count_nonzero()
    (a + b).backward()
    np.testing.assert_allclose(inp.grad.numpy(), grad, rtol=1e-5, atol=5e-9)
    assert torch.equal(inp.grad[:, 1::2], -inp.grad[:, ::2])


def test_branch_changes_the_opponent_only():
    cfg = p.hyperparameters(p.settings())
    bank, z, base, anchor = data(2)

    def evaluate(raw, phase):
        return c.replay(bank, [0, 1], raw, base, cfg, phase, anchors=anchor)

    change = z.copy()
    change[:, 33] += 14
    fixed, fg = evaluate(z, "fixed")
    fixed_other, fg_other = evaluate(change, "fixed")
    assert np.array_equal(fixed[:, 0], fixed_other[:, 0])
    assert np.array_equal(fg[:, :32], fg_other[:, :32])
    live, lg = evaluate(z, "league")
    live_other, lg_other = evaluate(change, "league")
    assert not np.array_equal(live[:, 0], live_other[:, 0])
    assert not np.array_equal(lg[:, :32], lg_other[:, :32])
    assert np.array_equal(live[:, [2, 6, 7]], fixed[:, [2, 6, 7]])


def test_uniform_policy_and_single_win():
    cfg = p.hyperparameters(p.settings())
    bank = np.zeros((1, 16, 16), np.int64)
    bank[0, 3, 9] = 8_000_000
    # The base cancels out no matter what its raw margins were.
    _, _, base, _ = data(1)
    for phase in p.STAGES:
        metrics, grad = c.replay(
            bank,
            [0],
            base,
            base,
            cfg,
            phase,
            anchors=None if phase == "supervised" else (base, base),
        )
        np.testing.assert_allclose(
            metrics[0, 2:], [1 / 256, 1 / 256, 15 / 256, 15 / 16, 0, 0], atol=1e-14
        )
        assert np.argmin(grad[0, 1:32:2]) == 3
        assert np.argmin(grad[0, 33::2]) == 9


def test_no_avoidable_regret():
    cfg = p.hyperparameters(p.settings())
    bank, z, base, _ = data(2)
    bank[:, :, :] = bank[:, 0:1, :]
    metrics, grad = c.replay(bank, [0, 1], z, base, cfg, "league", anchors=(z, base))
    assert not metrics[:, 4:].any()
    assert np.max(np.abs(grad)) < 1e-12


def test_invalid_inputs():
    bank, z, base, _ = data(3)
    cfg = p.hyperparameters(p.settings())
    for raw in (z[:, :32], z.astype(np.float64), z * np.nan):
        with pytest.raises(ValueError):
            c.replay(bank, [0, 1, 2], raw, base, cfg, "supervised")
    with pytest.raises(ValueError):
        g.logits(torch.tensor(z), torch.tensor(base, requires_grad=True))
    with pytest.raises(ValueError):
        g.objectives(torch.tensor(z), torch.tensor(base), g.tensors(bank, "cpu"), cfg, "fixed")
    with pytest.raises(ValueError):
        c.utility(bank.astype(float))
