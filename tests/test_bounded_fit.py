"""Exercise all three schedules, exact gradients at zero, and independent CPU replay."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from test_single_fit import Tiny, setup

from nanollm.workshop import bounded_fit as b

run = b.r


def fixture():
    rows, gains, panel, bank, games = setup()
    return rows, gains, panel, b.Bank(**vars(bank)), games


def test_interval_and_derivative():
    rows, _, panel, bank, _ = fixture()
    batch = bank.take(np.arange(len(rows)))
    raw = bank.tails[:, :2].clone().requires_grad_(True)
    zero = raw.detach()
    val = b.adjust(bank.fixed, raw, zero)
    assert torch.equal(val, bank.fixed)
    val.sum().backward()
    assert (raw.grad[:, 0] == 1 / 16).all() and (raw.grad[:, 1] == -1 / 16).all()
    x = zero * 8
    target = panel.project(b.api.policy(panel, x.numpy(), zero.numpy()))
    np.testing.assert_allclose(batch.center(x, zero, "bounded").numpy(), target, atol=1e-14, rtol=0)
    np.testing.assert_allclose(bank.project(x, zero).numpy(), target, atol=1e-14, rtol=0)
    assert np.max(np.abs(target - panel.project(panel.fixed()))) <= 0.25 + 1e-14
    with pytest.raises(ValueError):
        batch.center(x, zero, "guided")
    with pytest.raises(ValueError):
        b.adjust(bank.fixed, x.double(), zero)


def test_train_and_replay():
    branch = b.BRANCH
    rows, gains, panel, bank, games = fixture()
    seed = run.SEEDS[0]
    fixed = Tiny()
    seed_agent = Tiny()

    def check():
        return None

    trace = {}
    history = {}
    reference = None
    for role in run.ARMS[:3]:
        player = Tiny()
        opponent = Tiny() if role == "league" else None
        if role != "supervised":
            player.load_state_dict(seed_agent.state_dict())
        record, extra = run.optimize(
            player,
            bank,
            games,
            fixed,
            seed,
            branch,
            role,
            check,
            anchor=reference,
            opponent=opponent,
        )
        history[role] = record
        trace.update(extra)
        assert all(v["updates"] == 2 for v in record)
        assert player.parameters_for_test[:2].any()
        if opponent is not None:
            assert opponent.parameters_for_test[2:].any()
        if role == "supervised":
            seed_agent.load_state_dict(player.state_dict())
            raw = run.score(player, bank, check, "design")
            reference = bank.project(raw, run.score(fixed, bank, check, "design"))
    args = (rows, gains, seed, history, trace, reference.numpy(), panel)
    report = b.replay(*args)
    assert report["supervised_population"] == 18
    assert report["games"] == 12 * 19 and report["steps"] == 32 and report["max_mean_error"] < 1e-9
    trace["league.epoch0"][0, 0] += 0.001
    with pytest.raises(ValueError):
        b.replay(*args)


def test_controls():
    original = b.reference()
    assert original["tokens"] == run.digest(run.enc.TOKENS)
    if not b.FIT.exists():
        pytest.skip("Training to come")
    out = json.loads(b.FIT.read_bytes())
    assert out["protocol"] == b.api.RULES and out["audit"] == b.digest(Path(b.__file__))
    assert out["run"]["source"] == b.source()
    assert out["run"]["base"] == original["run"]["base"]
    assert out["run"]["prefix"] == original["run"]["prefix"]
    assert out["rows"] == 996 and len(out["checks"]) == 3
    for v in out["checks"].values():
        assert v["steps"] == 1008 and v["max_mean_error"] <= 1e-9
        assert 0 < v["largest_correction"] <= 0.25 + 1e-12
    assert set(out["training_metrics"]) == {"base", "prior", *out["checks"]}
