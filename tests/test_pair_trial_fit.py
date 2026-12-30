"""Compare exact gradients, the independent replay and the frozen trial policy."""

import importlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

audit = importlib.import_module("nanollm.workshop.pair_trial_audit")

f = audit.f
g = f.g


def test_one_code_from_one_tooth():
    data = torch.arange(2 * 17 * 35, dtype=torch.float32).reshape(2, 17, 35)
    scores = f.combine(data)
    assert scores.shape == (2, 440)
    for i in range(16):
        assert torch.equal(scores[:, 27 * i : 27 * (i + 1)], data[:, i, :27])
    assert torch.equal(scores[:, 432:], data[:, 16, 27:])
    with pytest.raises(ValueError):
        f.combine(data.double())
    with pytest.raises(ValueError):
        f.combine(data[:, 1:])


@pytest.mark.parametrize("phase", ["supervised", "direct", "league"])
def test_replay(phase):
    cfg = f.r.enc.settings()
    rng = np.random.default_rng(2026)
    n = 3
    y = rng.integers(200, 400, (n, 432, 8), dtype=np.int64) * g.c.DENOM
    incumbent = np.array([240, 392, 410]) * g.c.DENOM
    gains = g.gains(y, incumbent)
    assert not gains[0].any() and gains[2].min() > 0
    target = y.max(2).argmin(1)
    prior = g.prior(y.max(2), 1)
    delta = rng.normal(size=(n, 432)).astype(np.float32)
    anchor = rng.normal(size=(n, 432)) if phase != "supervised" else None
    attack = rng.normal(size=(n, 8)).astype(np.float32) if phase == "league" else None
    expected = audit.objectives(y, incumbent, target, anchor, delta, attack, prior, cfg)
    x = torch.tensor(delta, requires_grad=True)
    z = f.logits(x, torch.from_numpy(prior))
    if phase == "supervised":
        actual = dict(loss=f.F.cross_entropy(z, torch.from_numpy(target), reduction="none"))
    else:
        q = None if attack is None else torch.tensor(attack, requires_grad=True)
        before = torch.tensor(prior + anchor, requires_grad=True)
        actual = f.losses(z, torch.from_numpy(gains), before, q, cfg)
        assert actual["reward"][0].item() == 0.0
        actual["loss"].mean().backward()
        assert x.grad.abs().max() > 0 and before.grad is None
        if q is not None:
            assert q.grad is None
            x.grad = None
            actual["tester_loss"].mean().backward()
            assert x.grad is None and q.grad.abs().max() > 0
    assert set(actual) == set(expected)
    for k, v in actual.items():
        np.testing.assert_allclose(v.detach().numpy(), expected[k], rtol=1e-10, atol=1e-12)


def test_tester_and_designer_move_in_opposite_directions():
    cfg = f.r.enc.settings()
    x = torch.zeros((1, 432), dtype=torch.float64, requires_grad=True)
    y = torch.zeros((1, 8), dtype=torch.float64, requires_grad=True)
    matrix = torch.zeros((1, 432, 8), dtype=torch.int64)
    matrix[0, 4] = 200 * g.c.DENOM
    matrix[0, 4, 1] = 300 * g.c.DENOM
    result = f.losses(x, matrix, x.clone().detach(), y, cfg)
    (result["loss"] + result["tester_loss"]).sum().backward()
    assert x.grad[0, 4] < 0 and x.grad[0, 0] > 0
    assert y.grad[0, 1] > 0 and y.grad[0, 3] < 0


def test_frozen_trial_reconstructs_control():
    if not f.labels.TRAIN.exists():
        pytest.skip("Awaiting training measurements")
    note = json.loads(f.labels.TRAIN.read_text())
    options = audit.decoder(f.labels.feedback("train"))
    peak = np.stack([v.max(1) for v, _ in options])
    ids = audit.actions(g.prior(peak, 1), options)
    assert f.labels.stamp(ids) == note["controls"]["additive"]["choices"]
    assert f.labels.stamp(peak) == note["predicted"]


def test_trace_receipts():
    if not f.REPORT.exists():
        pytest.skip("Awaiting completed optimization")
    item = json.loads(f.REPORT.read_text())
    assert item["run"]["source"] == f.source()
    assert item["audit"] == f.digest(audit.Path(audit.__file__))
    for seed in f.r.SEEDS:
        check = item["checks"][str(seed)]
        assert check["games"] == 1024 * 12 and check["examples"] == 1024 * 16
        assert check["steps"] == 64 * 16 and check["max_mean_error"] <= 1e-8
