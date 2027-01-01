"""Compare the full bridge objective and gradients using NumPy and Torch."""

import numpy as np
import pytest

from atompile import bridge_game as a


def example(n):
    rng = np.random.default_rng(3376 + n)
    index = rng.integers(0, a.ACTIVE, (n, 15))
    index[:, 0] = 1
    raw = rng.integers(-10 * a.UNIT, 10 * a.UNIT, (n, 4))
    estimate = raw + rng.integers(-2 * a.UNIT, 2 * a.UNIT, (n, 4))
    bank = a.Bank(index, estimate.clip(-10 * a.UNIT, 10 * a.UNIT), raw)
    z = rng.normal(size=(3, a.CONTEXTS, 6)).astype(np.float32)
    return bank, *z


@pytest.mark.parametrize("n", [8, 137, 4097])
@pytest.mark.parametrize("phase", a.STAGES)
def test_game_and_derivative(phase, n):
    torch = pytest.importorskip("torch")
    from nanollm.workshop import bridge_loss as op

    bank, base, x, y = example(n)
    cfg = a.settings()["optimizer"]
    order = a.order(bank, a.SEEDS[0], 3, phase)
    teacher = None if phase == "supervised" else y
    actual, grad = a.replay(bank, order, x, base, cfg, phase, anchors=teacher)
    anchor = None if teacher is None else torch.tensor(teacher)
    metrics, delta = op.step(
        op.tensors(bank), order, torch.tensor(x), torch.tensor(base), cfg, phase, anchors=anchor
    )
    np.testing.assert_allclose(actual, metrics.numpy(), rtol=0, atol=3e-12)
    np.testing.assert_allclose(grad, delta.numpy(), atol=2e-10, rtol=2e-7)
    assert not grad[a.ACTIVE :].any()
    assert np.count_nonzero(grad[:, :2]) and np.count_nonzero(grad[:, 2:])
    assert np.array_equal(grad[:, 0], -grad[:, 1])


def test_no_gradients_for_a_term_not_used():
    bank, base, x, y = example(24)
    bank.terms[:] = 0
    cfg = a.settings()["optimizer"]
    order = a.order(bank, a.SEEDS[0], 2, "league")
    _, grad = a.replay(bank, order, x, base, cfg, "league", anchors=y)
    assert not grad[1:].any()
    order[0, 0] = order[1, 0]
    with pytest.raises(ValueError):
        a.replay(bank, order, x, base, cfg, "league", anchors=y)
