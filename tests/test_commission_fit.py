"""Synthetic score checks. No model weights or held-out measurements are needed."""

import numpy as np
import pytest
import torch

from nanollm.transmission import commission as study
from nanollm.transmission import commission_choices as choices
from nanollm.transmission import commission_fit as fit


def test_exact_legal_partition_and_loss():
    x = torch.tensor([[1.0, 5.0, 2.0, 7.0], [1.0, 2.0, 3.0, 4.0]], requires_grad=True)
    bg = torch.tensor([[1.5, 2.5], [2.0, 3.0]])
    logp, nll = fit.distribution(x, bg.logsumexp(-1), torch.tensor([2, 1]))
    unrestricted = torch.cat([x, bg], 1).softmax(-1)[:, [2, 1]]
    torch.testing.assert_close(logp.exp(), unrestricted / unrestricted.sum(1, keepdim=True))
    torch.testing.assert_close((-nll).exp(), unrestricted.sum(-1))
    loss, n = fit.teach(logp, nll, torch.tensor([[0.5, 0.4], [0.0, 0.0]]), 0.1)
    assert n == 1
    torch.testing.assert_close(loss, -0.9 * logp[0, 0] - 0.1 * unrestricted[0, 0].log())
    loss.backward()
    assert not x.grad[1].any() and x.grad[0, 2] < 0
    assert fit.teach(logp, nll, torch.ones((2, 2)), 0.1) == (None, 0)


def test_signed_utility_duels_and_opponent_order():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(342)
        logp = torch.tensor([[-1100.0, -1100.0, 0.0]])
        below = torch.tensor([[0.0, -1100.0, -1100.0]])
        above = torch.tensor([[-1100.0, 0.0, -1100.0]])
        utility = torch.tensor([[0.2, 0.8, 0.55]])
        a, b, j, r = fit.duels(logp, [below, above], utility, 256)
        assert set(j.flatten().tolist()) == {-1, 0, 1}
        assert not r.requires_grad and torch.all(a == 2)
        assert torch.all(b[j == 0] == 0) and torch.all(b[j == 1] == 1)
        assert torch.all(r[j == 0] > 0) and torch.all(r[j == 1] < 0)
        assert torch.all(r[j == -1] == 0)
        assert torch.all(b[j == -1] == 2)
        with pytest.raises(ValueError):
            fit.duels(logp, [above], utility, 1)


def test_gradient_agrees_with_exact_two_move_game():
    # Enumerate pairs of independent responses and rewards. The second response is
    # used for the baseline of the first and vice versa.
    p = torch.tensor([-0.4, 0.1], requires_grad=True)
    pi = p.softmax(0)
    logpi = p.log_softmax(0)
    reward = torch.tensor([-0.82, 0.6])
    exact = torch.autograd.grad(-(pi * reward).sum(), p)[0]
    loss = 0
    for a in (0, 1):
        for b in (0, 1):
            sample = torch.tensor([[a, b]])
            v = fit.gradient_loss(
                logpi[None, :], sample, reward[sample], logpi.detach()[None, :], 0, 0
            )[0]
            loss = loss + v * (pi[a] * pi[b]).detach()
    torch.testing.assert_close(exact, torch.autograd.grad(loss, p)[0])


def test_examples_and_sensor_fields():
    d = choices.Data({"test": ["a", "b"]}, {"play": np.array([[2.0, 3.0]])}, {}, "010")
    sig = d.receipt()
    d.rewards["play"][0, 0] = 1
    assert d.receipt()["rewards"] != sig["rewards"]
    assert len({fit.ACTION_ID[k] for k in study.CODES}) == 18


def test_feedback_training_and_lock_on_synthetic_logits(tmp_path):
    from test_decoder import tiny

    from nanollm.posttrain.adapter import SparseLoRA
    from nanollm.posttrain.decoder import Decoder, LoRAConfig, capture

    torch.manual_seed(1942)
    model = tiny("gpt-oss")
    model.projection = torch.nn.Linear(48, len(fit.ACTIONS) + 3, bias=False).requires_grad_(False)
    batches = {}
    rewards = {}
    prompts = {}
    rng = np.random.default_rng(44)
    for role, n in zip(study.ROLES, (16, 16, 32, 16), strict=True):
        prompts[role] = ["fixture"] * n
        batch = capture(model, 1, torch.randint(0, 105, (n, 4)), torch.tensor([4] * n))
        batches[role] = [(list(range(n)), batch)]
        if role != "test":
            rewards[role] = rng.random((n, len(study.CODES)))
    data = choices.Data(prompts, rewards, {}, "111")
    head = SparseLoRA(48, 4, model.softcap, outputs=len(fit.ACTIONS), scale=0.62)
    policy = Decoder(model, LoRAConfig(1, 3, 6), head, torch.arange(len(fit.ACTIONS)))
    runner = fit.Trainer(tmp_path, policy, batches, data, study.plan())
    selected = runner.train()
    assert len(runner.games) == 16 * 8
    assert sum(h["training"].get("duels", 0) for h in runner.rows) == 16 * 16 * 8
    assert len(runner.rows) == 15
    pred = runner.predict(selected)
    fit_record = dict(history=runner.rows, choice=selected, inputs=data.receipt())
    sealed = dict(predictions=pred, choice=selected, inputs=data.receipt())
    assert choices.check_predictions(sealed, data, fit_record) == selected
    assert len(runner.past) == 9
