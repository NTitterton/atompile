"""Protect the information boundary in learning, inference and portable deployment."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import probe_game as pg
from nanollm.gears import probe_picker as cpu
from nanollm.gears import turn_arrays as ta
from nanollm.gears.turn_exam import questions

policy = pytest.importorskip("nanollm.posttrain.probe_policy", exc_type=ModuleNotFoundError)
torch = policy.torch


def sample(role="train"):
    rows = tuple(dict(q, cohort=role) for q in questions()[:12])
    rng = np.random.default_rng(802)
    h = rng.integers(-5, 5, (12, ta.WIDTH)).astype(np.float32)
    readings = rng.random((12, ta.N, pg.TRIALS))
    readings[readings < 0.2] = 0
    observations = dict(
        delivery=readings, passed=readings > 0, league=rng.uniform(-1, 1, (12, ta.N))
    )
    data = pg.Inputs.make(rows, observations, h)
    labels = rng.random((12, ta.N, 4))
    return data, ta.Game(rows, labels, labels > 0)


def config():
    cfg = json.loads(Path("configs/five-probes.json").read_bytes())
    cfg["fit"].update(batch=6, epochs=2)
    return cfg


def designer(mode):
    x, y = sample()
    model = policy.Designer(mode, 617)
    log = list(policy.train(model, x, y, config(), "supervised", 617))
    assert len(log) == 2
    assert all(r["searches"] == 12 and r["updates"] == 2 and r["duels"] == 0 for r in log)
    return model


def deploy(model):
    arrays = {k: np.stack([v.detach().numpy()] * 3) for k, v in model.state_dict().items()}
    return cpu.Searcher(model.mode, arrays)


@pytest.mark.parametrize("mode", pg.MODES)
def test_replay_and_terminal_likelihood(mode):
    model = designer(mode)
    x, _ = sample("play")
    sim = policy.Simulator(x, mode)
    ids = torch.arange(12)
    sample_trace = policy.rollout(model, sim, ids, stream=policy.generator(617, 3))
    other = policy.rollout(policy.frozen(model), sim, ids, replay=sample_trace.sequence)
    assert torch.equal(sample_trace.chosen_logp(), other.chosen_logp())
    assert not sample_trace.kl(other).detach().any()
    distribution = sample_trace.logp
    assert len(distribution) == 6 and distribution[-1].shape == (12, 5)
    for i, (lp, k) in enumerate(zip(distribution[:-1], sample_trace.actions.T, strict=True)):
        assert ((lp.exp() != 0).sum(1) == 75 - i).all()
        assert (lp.exp()[ids, k] > 0).all()
    assert torch.all(sample_trace.entropy() > 0)
    assert torch.equal(sample_trace.winner, sample_trace.sequence[ids, sample_trace.slot])
    sample_trace.chosen_logp().mean().backward()
    for key, value in model.named_parameters():
        assert value.grad is not None and torch.isfinite(value.grad).all(), key
    for i, k in ((1, sample_trace.actions[:, 0]), (5, 5), (0, -1)):
        seq = sample_trace.sequence
        seq[:, i] = k
        with pytest.raises(ValueError):
            policy.rollout(model, sim, ids, replay=seq)


@pytest.mark.parametrize("mode", pg.MODES)
def test_comparison_and_deterministic_play(mode):
    sft = designer(mode)
    data, game = sample("play")
    options = config()
    logs = {}
    for stage in ("league", "direct", "league"):
        fresh = copy.deepcopy(sft)
        log = list(policy.train(fresh, data, game, options, stage, 617))
        values = deploy(fresh).serialize()
        if stage in logs:
            assert logs[stage] == (values, log)
        logs[stage] = values, log
        assert sum(v["searches"] for v in log) == 96
        assert sum(v["probes"] for v in log) == 480
        assert sum(v["duels"] for v in log) == (96 if stage == "league" else 0)
    assert logs["direct"][0] != logs["league"][0]
    for role in ("train", "test", "validation"):
        x, y = sample(role)
        with pytest.raises(ValueError):
            list(policy.train(sft, x, y, options, "league", 617))
    assert policy.advantage(torch.tensor([1.0, -1, 0, 2]), 2).tolist() == [2, -2, -2, 2]


@pytest.mark.parametrize("mode", pg.MODES)
def test_public_ensemble_matches_independent_torch_and_rejects_changes(tmp_path, mode):
    model = designer(mode)
    x, _ = sample("validation")
    weights = deploy(model)
    path = tmp_path / "probe.safetensors"
    path.write_bytes(weights.serialize())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    player = cpu.Searcher.open(path, sha256=sha, mode=mode)
    with pytest.raises(ValueError):
        cpu.Searcher.open(path, sha256="a" * 64, mode=mode)
    sim = policy.Simulator(x, mode)
    sim.request = sim.request.double()
    sim.moves = sim.moves.double()
    sim._signals = sim._signals.double()
    if sim.hidden is not None:
        sim.hidden = sim.hidden.double()
    ref = policy.rollout(model.double(), sim, torch.arange(len(x)))
    decision = player.search(x, seed=617)
    np.testing.assert_array_equal(decision.attempts, ref.actions.numpy())
    np.testing.assert_array_equal(decision.submitted, ref.winner.numpy())
    for lp, p in zip(ref.logp, decision.probabilities, strict=True):
        np.testing.assert_allclose(lp.detach().exp().numpy(), p, atol=1e-12, rtol=1e-12)
    fixed = player.search(x, fixed=True)
    order = np.argsort(-decision.probabilities[0].round(8), axis=1, kind="stable")[:, :5]
    np.testing.assert_array_equal(order, fixed.attempts)
    # Alter every observation that the adaptive policy did not buy.
    changed = copy.deepcopy(x)
    keep = np.zeros(x.signals.shape[:2], bool)
    keep[np.arange(len(x))[:, None], decision.attempts] = True
    changed.signals[~keep] = 0
    check = player.search(changed)
    for a, b in zip(decision.probabilities, check.probabilities, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    if mode == "geometry":
        changed.hidden.fill(0)
        np.testing.assert_array_equal(player.search(changed).submitted, decision.submitted)


def test_policy_in_private_game():
    env = pytest.importorskip("nanollm.probe_env", exc_type=ModuleNotFoundError)
    x, game = sample("play")
    policy = deploy(designer("joint"))
    actual = policy.search(x)
    e = env.ProbeDuel(x, game)
    for i in (0, 2, 4):
        obs, _ = e.reset(seed=321, options={"index": i})
        for step in range(pg.CALLS + 1):
            picks = {p: policy.act(view) for p, view in obs.items()}
            want = actual.attempts[i, step] if step < pg.CALLS else actual.submitted[i]
            assert picks == {"left": want, "right": want}
            obs, r, done, _, _ = e.step(picks)
            assert all(v == 0 for v in r.values())
        assert all(done.values())
