"""Independent exact expectations, including a nonlocal imbalance penalty."""

from itertools import product

import numpy as np
import pytest
import torch

from nanollm.workshop import pattern_payoff as p
from nanollm.workshop import pattern_teacher as t

a = p.a
CFG = dict(designer_kl=0.025, tester_kl=0.05)


def example(n=2):
    rng = np.random.default_rng(3213)
    z = torch.tensor(rng.normal(size=(n, 16, 4)), requires_grad=True)
    raw = torch.tensor(rng.integers(0, 10**13, (n, 8, 16, 256), dtype=np.int64))
    ref = torch.tensor(rng.normal(size=(n, 16, 4)), requires_grad=True)
    q = torch.tensor(rng.normal(size=(n, 8)), requires_grad=True)
    return z, raw, ref, q


def test_enumeration():
    # Allow five binary teeth on a ring, including positions 15 and 0.
    # All other sites are fixed at their first code. Sum all 32 patterns.
    z, raw, _, _ = example(1)
    sites = (0, 2, 7, 13, 15)
    allowed = np.zeros((16, 4))
    allowed[:, 0] = 1.0
    allowed[list(sites), 0] = [0.1, 0.4, 0.7, 0.65, 0.9]
    allowed[:, 1] = 1 - allowed[:, 0]
    blocked = {a.game.read(x) for x in ["1" + "0" * 14 + "1", "0" * 16]}
    matrix = p.exclusions(blocked, "cpu")
    lp = torch.tensor(allowed).log().clamp(min=-1000)[None]
    cost, fault = p.payoff(lp, raw, matrix)
    brute = np.zeros(8)
    expected = 0.0
    for bits in product(range(2), repeat=len(sites)):
        values = [0] * 16
        prob = 1.0
        for i, k in zip(sites, bits, strict=True):
            values[i] = k
            prob *= allowed[i, k]
        word = "".join(map(str, values))
        if a.game.read(word) in blocked:
            expected += prob
        total = np.zeros(8)
        for j in range(16):
            selected = sum(values[(j + k) % 16] * 4 ** (3 - k) for k in range(4))
            total += raw[0, :, j, selected].numpy()
        brute += prob * total / a.SCALE
    assert fault.item() == pytest.approx(expected, abs=1e-14)
    np.testing.assert_allclose(cost.numpy()[0], brute + a.FINE * expected, atol=1e-12, rtol=1e-12)


def test_gradients():
    z, raw, ref, q = example()
    blocked = t.excluded()
    matrix = p.exclusions(blocked, "cpu")
    assert matrix.shape == (17619, 64)
    assert matrix.sum(-1).eq(16).all()
    res = p.objectives(z, raw, ref, q, matrix, CFG)
    key = a.digit_table(blocked)

    def compare():
        return a.reference(
            z.detach().numpy(), raw.numpy(), ref.detach().numpy(), q.detach().numpy(), key, CFG
        )

    check = compare()
    for k, v in res.items():
        np.testing.assert_allclose(v.detach().numpy(), check[k], atol=1e-13, rtol=1e-12)
    g, h, frozen = torch.autograd.grad(
        res["loss"].sum(), (z, q, ref), allow_unused=True, retain_graph=True
    )
    assert h is None and frozen is None
    x, y, w = torch.autograd.grad(res["tester_loss"].sum(), (z, q, ref), allow_unused=True)
    assert x is None and w is None
    step = 1e-5
    for grad, param, index, field in ((g, z, (1, 15, 2), "loss"), (y, q, (0, 3), "tester_loss")):
        with torch.no_grad():
            param[index] += step
            left = compare()[field].sum()
            param[index] -= 2 * step
            right = compare()[field].sum()
            param[index] += step
        assert grad[index].item() == pytest.approx((left - right) / (2 * step), rel=1e-5, abs=1e-8)


def test_expectation_and_teacher():
    cfg = t.a.settings()["fit"]
    z, raw, _, q = example()
    zero = torch.zeros_like(z)
    blocked = t.excluded()
    matrix = p.exclusions(blocked, "cpu")
    res = p.objectives(zero, raw, zero, q * 0, matrix, cfg)
    assert res["illegal"][0].item() == pytest.approx(17619 / 4**16)
    expected = raw.double().mean(-1).sum(2).mean(1) / a.SCALE + 17619 / 4**16 * a.FINE
    torch.testing.assert_close(-res["reward"], expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(res["loss"], expected)
    torch.testing.assert_close(res["tester_loss"], -expected)
    targets = z.detach().argmax(-1)
    x = p.imitate(z, targets)
    np.testing.assert_allclose(
        x.detach().numpy(), a.cross_entropy(z.detach().numpy(), targets.numpy()), rtol=1e-12
    )
    data = a.describe(z.detach().numpy(), targets.numpy(), raw.numpy(), blocked)
    assert data["matched"] == 32 and data["all_matched"] == 2
    chosen = a.choice(z.detach().numpy())
    costs = []
    for i, word in enumerate(chosen):
        direct = raw.numpy()[i][:, np.arange(16), a.c.selected(word)].sum(1)
        costs.append(direct / a.SCALE + a.FINE * (a.game.read(word) in blocked))
    assert data["mean"] == pytest.approx(np.mean(costs))
    assert data["worst_mean"] == pytest.approx(np.max(costs, axis=1).mean())


def test_policy_names_and_order():
    cfg = t.a.settings()["fit"]
    for s in a.game.SEEDS:
        names = {a.label(s, k) for k in a.ARMS}
        assert len(names) == 4 and names <= set(a.DESIGNERS + a.TESTERS)
        for mode in (True, False):
            batches = a.order(cfg, 1024, s, 0, mode)
            assert batches.shape == (64, 16)
            assert sorted(batches.ravel()) == list(range(1024))
            assert not np.array_equal(batches, a.order(cfg, 1024, s, 1, mode))
    with pytest.raises(ValueError):
        a.order(cfg, 1025, s, 0, True)
    assert a.choice(np.ones((1, 16, 4))) == ["0" * 16]
    logits = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=float)
    np.testing.assert_array_equal(a.attack(logits, logits), logits * 0)


@pytest.mark.parametrize("bad", [[1, 1], [4**16], [-1], [True]])
def test_bad_digits(bad):
    with pytest.raises(ValueError):
        a.digit_table(bad)
