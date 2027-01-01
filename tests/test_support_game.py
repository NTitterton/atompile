"""A CPU replay of the repair game, including gradients to both answer heads."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from atompile import support_policy as cpu


def example(n=4):
    rng = np.random.default_rng(37313)
    questions = []
    targets = []
    for j in range(n):
        label = f"train-{j // 2:03d}-{j % 2}"
        q = dict(
            id=label,
            removed=[0, 1, 2, 3, 4],
            inputs=dict(fills=[[8, 0, 1, 0, v] for v in [121, 32, 1250, 55]]),
        )
        costs = rng.integers(-50000000, 150000001, (4, 4))
        if j % 2:
            costs[-1, :] = cpu.p.FLOOR
        targets.append(dict(id=label, margins=costs.tolist()))
        questions.append(q)
    return questions, targets


def game():
    torch = pytest.importorskip("torch")
    from nanollm.workshop import support_game

    return torch, support_game


def test_menus():
    questions, targets = example()
    bank = cpu.lessons(questions, targets)
    prior = cpu.inputs(questions)
    assert np.array_equal(prior[0], np.arcsinh(np.array([121, 32, 1250, 55]) / 2000))
    true = np.asarray([z["margins"] for z in targets]) / cpu.p.SCALE
    assert bank.margin.shape == (16, 4, 4)
    for i in range(16):
        for j in range(4):
            at = (i % 4 + j) % 4
            np.testing.assert_array_equal(bank.margin[i, j], true[i // 4, at])
            assert bank.prior[i, j] == prior[i // 4, at]
    for k in range(4):
        np.testing.assert_array_equal(cpu.physical(bank.margin)[:, k], true)
        np.testing.assert_array_equal(cpu.physical(bank.prior)[:, k], prior)


def test_no_foreign_data():
    q, t = example()
    fork = deepcopy(t)
    fork[1]["margins"][2][3] = cpu.p.FLOOR - 1
    with pytest.raises(ValueError):
        cpu.lessons(q, fork)
    with pytest.raises(ValueError):
        cpu.lessons(q, t[::-1])
    q[0]["removed"][-1] = cpu.p.HOLDOUT
    with pytest.raises(ValueError):
        cpu.lessons(q, t)
    with pytest.raises(ValueError):
        cpu.physical(np.zeros((3, 4)))


def trial():
    rng = np.random.default_rng(4)
    bank = cpu.lessons(*example())
    cfg = cpu.p.settings()["optimizer"]
    index = rng.permutation(16)
    base = rng.standard_normal((16, 20), np.float32) * 6
    z = base + rng.standard_normal(base.shape, np.float32)
    ref = base + rng.standard_normal(base.shape, np.float32)
    return bank, cfg, index, z, base, ref


@pytest.mark.parametrize("phase", cpu.p.STAGES)
def test_values_and_derivatives(phase):
    torch, g = game()
    bank, cfg, index, z, base, ref = trial()
    teach = phase == "supervised"
    metrics, grad = cpu.replay(
        bank, index, z, base, cfg, phase, anchors=None if teach else (ref, base)
    )
    a = torch.tensor(z, requires_grad=True)
    b = torch.tensor(base)
    anchor = torch.tensor(ref, requires_grad=True)
    menu = g.tensors(bank, "cpu").take(torch.tensor(index))
    data = g.objectives(a, b, menu, cfg, phase, anchors=None if teach else (anchor, b))
    assert data.shape == (16, len(cpu.LOSS))
    np.testing.assert_allclose(metrics, data.detach().numpy(), rtol=0, atol=2e-14)
    for k in (0, 1):
        vec, teacher = torch.autograd.grad(
            data[:, k].mean(), (a, anchor), retain_graph=True, allow_unused=True
        )
        assert teacher is None
        excluded = vec[:, 4:] if k == 0 else vec[:, :4]
        assert torch.count_nonzero(excluded) == 0
        assert torch.count_nonzero(vec) > 0
    data[:, :2].sum(dim=-1).mean().backward()
    np.testing.assert_allclose(a.grad.numpy(), grad, atol=3e-9, rtol=1e-7)
    assert anchor.grad is None


def test_the_opponents_change_only_in_self_play():
    torch, g = game()
    bank, cfg, index, z, base, ref = trial()
    menu = g.tensors(bank, "cpu").take(torch.tensor(index))
    other = torch.tensor(base)

    def update(phase, edit):
        current = z.copy()
        if edit == "challenge":
            current[:, 4::4] += 6
        elif edit == "design":
            current[:, 0] += 6
        a = torch.tensor(current, requires_grad=True)
        terms = g.objectives(a, other, menu, cfg, phase, anchors=(torch.tensor(ref), other))
        return torch.autograd.grad(terms[:, :2].sum(), a)[0]

    for phase in ("fixed", "league"):
        first = update(phase, None)
        for name, cols in (("challenge", slice(4)), ("design", slice(4, 20))):
            assert torch.equal(first[:, cols], update(phase, name)[:, cols]) == (phase == "fixed")


def test_best_worst_and_uniform():
    bank = cpu.Bank(np.zeros((1, 4)), np.array([[[-2.0, 0, 1, 3], [1] * 4, [2] * 4, [3] * 4]]))
    raw = np.zeros((1, 20), np.float32)
    cfg = cpu.p.settings()["optimizer"]
    report, _ = cpu.replay(bank, [0], raw, raw, cfg, "supervised")
    obs = dict(zip(cpu.LOSS, report[0], strict=True))
    assert obs["margin"] == pytest.approx(1.0)
    assert obs["regret"] == pytest.approx(2.0)
    assert obs["utility"] == pytest.approx(obs["against_uniform"])
    assert obs["design_ce"] == pytest.approx(np.log(4))
    assert obs["challenge_ce"] == pytest.approx(np.log(4))


def test_bad_anchors():
    torch, g = game()
    bank, cfg, index, z, base, ref = trial()
    for phase in cpu.p.STAGES:
        anchors = (ref, base) if phase == "supervised" else None
        with pytest.raises(ValueError):
            cpu.replay(bank, index, z, base, cfg, phase, anchors=anchors)
        with pytest.raises(ValueError):
            g.objectives(
                torch.tensor(z),
                torch.tensor(base),
                g.tensors(bank, "cpu"),
                cfg,
                phase,
                anchors=anchors,
            )
    with pytest.raises(ValueError):
        g.logits(torch.tensor(z), torch.tensor(base, requires_grad=True), g.tensors(bank, "cpu"))
    z[0, 0] = np.nan
    with pytest.raises(ValueError):
        cpu.policies(z, base, bank.prior)
