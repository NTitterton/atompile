"""Fixed challenge, exact replay and the same gear risk under a shuffled tester."""

import json

import numpy as np
import pytest
import torch

from nanollm.workshop import one_challenge as run

s = run.rules


def test_original_token_source():
    assert run.token_reference() == run.digest(run.r.enc.TOKENS)


def test_held_challenge():
    assert s.settings()["condition"] == 5
    payoff = np.zeros((3, 48, 8), dtype=np.int64)
    payoff[:, 0, :] = 8
    payoff[:, 1, 5] = -4
    payoff[:, 2, 6] = -4
    independent = s.fixed(payoff)
    assert (independent[:, 0, :] == 8).all()
    assert (independent[:, 1, :] == -4).all()
    assert not independent[:, 2:, :].any()
    assert np.array_equal(independent.mean(2), payoff[:, :, 5])
    assert not np.shares_memory(independent, payoff)
    for w in (payoff[:, :4], payoff.astype(float), payoff[:0]):
        with pytest.raises(ValueError):
            s.fixed(w)
    payoff[0, 0, 0] = 0
    with pytest.raises(ValueError):
        s.fixed(payoff)


def test_fixed_gradient():
    rng = np.random.default_rng(534)
    raw = -4 * rng.integers(0, 2, (7, 48, 8))
    raw[:, 2] = 8
    z = torch.tensor(rng.normal(size=(7, 48)), requires_grad=True)
    target = torch.tensor(s.fixed(raw))
    q = torch.zeros((7, 8), dtype=torch.double)
    original = run.r.original.objectives(z, target, z.detach(), q, run.r.enc.settings())
    goal = -(z.softmax(1) * torch.tensor(raw[:, :, 5] / 8)).sum(1)
    np.testing.assert_allclose(goal.detach().numpy(), original["loss"].detach().numpy(), atol=1e-12)
    lhs = torch.autograd.grad(goal.sum(), z)[0]
    rhs = torch.autograd.grad(original["loss"].sum(), z)[0]
    torch.testing.assert_close(lhs, rhs, rtol=1e-10, atol=1e-12)


def test_frozen_verification():
    a = {"foo": torch.ones(5)}
    run.identical(a, a)
    for changed in ({}, {"foo": torch.ones(5, dtype=torch.float64)}, {"foo": torch.zeros(5)}):
        with pytest.raises(ValueError):
            run.identical(a, changed)


def test_rank_and_risk():
    assert np.flatnonzero(s.catches((1 << 5) | (1 << 113))).tolist() == [1, 5]
    affected = np.eye(8, dtype=bool)
    paired = s.exposure(affected, np.eye(8))
    assert paired["fixed"] == paired["pooled"] == paired["uniform"] == 1 / 8
    assert paired["learned"] == paired["possible"] == 1.0
    assert paired["conditional_difference"] == 7 / 8
    random = s.exposure(affected, np.full((8, 8), 0.125))
    assert random["conditional_difference"] == 0
    for invalid in (np.zeros((8, 8)), np.full((8, 8), np.nan), np.eye(8)[:7]):
        with pytest.raises(ValueError):
            s.exposure(affected, invalid)


def test_ensemble_and_tester():
    words = [s.s.name(i) for i in range(11)]
    players = {seed: np.zeros((len(words), 64), np.float32) for seed in s.SEEDS}
    base = np.zeros((len(words), 72), np.float32)
    prior = np.zeros((len(words), 48), np.int64)
    assert s.ensemble(words, base, players, prior) == [0] * len(words)
    prior[:, 4] = s.p.SCALE
    assert s.ensemble(words, base, players, prior) == [4] * len(words)
    raw = {k: np.zeros((s.play.WIDTH, s.play.dims(k)), np.float32) for k in s.play.order.SCORES}
    val = s.distribution(s.play.pack(raw))
    np.testing.assert_allclose(val, 0.125)
    for seed in s.SEEDS:
        raw[f"new-tester-{seed}"][:, 4] = 2.0
    val = s.distribution(s.play.pack(raw))
    np.testing.assert_allclose(val[:, 4], np.exp(2) / (7 + np.exp(2)))


def test_record():
    if not s.FIT.exists():
        pytest.skip("Run the fixed game first")
    data = json.loads(s.FIT.read_bytes())
    assert data["study"] == s.PIN and data["original"] == s.settings()["sources"][str(s.p.FIT)]
    assert data["run"]["fixed_steps"] == data["run"]["control_steps"] == 576
    assert data["run"]["parameters"] == 331776
    assert data["recipe"]["source"][run.__name__] == run.digest(run.Path(run.__file__))
    for seed in map(str, s.SEEDS):
        assert data["run"]["seeds"][seed]["control_equal"]
        checks = data["checks"][seed]
        assert checks["steps"] == 192 and checks["examples"] == 3072
        assert checks["max_mean_error"] < 1e-8
