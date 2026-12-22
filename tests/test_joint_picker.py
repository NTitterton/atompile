"""Check the eight-choice game, the sampled gradients and portable neural policies."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears import joint
from nanollm.gears import joint_motion as jm
from nanollm.gears import joint_picker as jp


@pytest.fixture
def fit(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import joint_fit

    from nanollm.posttrain import joint_policy

    torch.set_num_threads(1)
    return joint_fit, joint_policy, torch


def observation(n=10):
    g = np.random.default_rng(153)

    def sample(*shape):
        return g.normal(size=shape).astype(np.float32)

    return jp.Inputs(
        sample(n, len(jp.CONTEXT)), sample(n, jp.HIDDEN), sample(n, 15, len(jp.FEATURES))
    )


def test_geometry_and_proposals_can_be_read_without_grades():
    stock = jm.fast_command.grid().data[jm.PAIR_INDEX]
    bank = jm.Bank(np.broadcast_to(stock, jm.SHAPE))
    rows, h = jm.questions()
    prompts = [r["prompt"] for r in rows[:3]]
    moves = np.full((3, 15), 42, dtype=int)
    obs = jp.observe(bank, prompts, h[:3], moves)
    assert obs.assemblies.shape == (3, 15, 102)
    assert not obs.assemblies[0, 0, :30].any()
    assert obs.assemblies[0, 1, jp.FEATURES.index("follower_loss_k")] == np.float32(0.608)
    assert len(set(jp.FEATURES)) == len(jp.FEATURES)
    assert not jp.physical(obs.arrays("suggested")[2]).any()
    with pytest.raises(ValueError, match="Incomplete"):
        replace(obs, state=h[:4])


def test_tester_chooses_weak_conditions_and_only_observes_features(fit):
    _, pol, torch = fit
    pay = torch.arange(32).reshape(1, 8, 4)
    g = torch.Generator().manual_seed(143)
    x = torch.zeros(1, 8)
    y = torch.zeros(1, 4)
    old = torch.zeros(1, 8)
    old[0, 2] = 1
    case = torch.zeros(1, 4)
    case[0, 1] = 1
    a, b, r, s = pol.matches(pay, x, y, old, case, 8, g)
    assert torch.equal(r[:, :4], -s[:, :4])
    assert torch.equal(r[:, 4:], pay[0, a[:, 4:], 1])
    assert torch.equal(-s[:, 4:], pay[0, 2, b[:, 4:]])
    rates = torch.zeros(1, 2, requires_grad=True)
    reward = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    loss = pol.loss(rates, torch.tensor([[0, 1, 0, 1]]), reward, 0.0)
    loss.backward()
    assert rates.grad[0, 0] < 0 < rates.grad[0, 1]
    with pytest.raises(ValueError, match="sampled"):
        pol.loss(rates, torch.tensor([[0]]), torch.ones(1, 1), 0.0)


def test_designer_scores_commute_with_action_permutations(fit):
    _, pol, torch = fit
    obs = observation()
    z = obs.arrays("suggested")
    center, scale = obs.normalize()
    order = np.array([0, 2, 3, 5, 4, 6, 7, 1])
    for role in jp.RULES:
        tester, state = jp.role(role)
        net = pol.Net(tester=tester, state=state)
        weights = net.export()
        jp.checked(weights, jp.dimensions(role))
        q, h, a = z
        logits = net(torch.tensor(q), torch.tensor((h - center) * scale), torch.tensor(a))
        expected = logits.softmax(1).detach().numpy()
        p = jp.forward(role, weights, z, center, scale)
        np.testing.assert_allclose(p, expected, atol=2e-7, rtol=0)
        new = jp.forward(role, weights, (q, h, a[:, order]), center, scale)
        np.testing.assert_allclose(new, p if tester else p[:, order], atol=1e-12, rtol=0)
        if not state:
            np.testing.assert_array_equal(
                p, jp.forward(role, weights, (q, h * 0, a), center, scale)
            )


def test_training_validation_and_export_do_not_open_test_returns(fit, tmp_path):
    cmd, pol, _ = fit
    obs = observation(16)
    study = joint.settings()
    cfg = study["training"]
    cfg.update(minibatch=6, samples=4, save_every=2, updates={"supervised": 4, "reinforcement": 4})
    idx = {"train": list(range(8)), "validation": list(range(8, 12)), "test": list(range(12, 16))}
    data = cmd.Designs(obs, [], [], study, idx)
    rng = np.random.default_rng(1851)
    y = {k: rng.random((n, 15, 4)) for k, n in [("train", 8), ("validation", 4)]}
    with pytest.raises(ValueError, match="Only train"):
        cmd.credit("test")
    m, log = cmd.train(data, y, "matched")
    proof = cmd.summarize(data, y, m, log)
    assert list(proof["scores"]["train"]) == study["controls"]
    dest = tmp_path / "weights.safetensors"
    dest.write_bytes(m.serialize())
    restored = jp.Players.open(dest, library="matched", sha256=digest(dest))
    for k in jp.RULES:
        assert np.array_equal(m.predict(obs, policy=k), restored.predict(obs, policy=k))
    chosen = m.choose(obs)
    assert set(map(int, chosen)) <= set(joint.LIBRARIES["matched"])
    with pytest.raises(ValueError, match="layout"):
        jp.Players.open(dest, library="suggested", sha256=digest(dest))
    with pytest.raises(ValueError, match="digest"):
        jp.Players.open(dest, library="matched", sha256="0" * 64)
    with pytest.raises(ValueError, match="seed"):
        m.predict(obs, seed=0)
    first = log[str(jp.SEEDS[0])]["league"]
    first["selected"] += 1
    with pytest.raises(ValueError, match="selection"):
        cmd.summarize(data, y, m, log)


def test_training_budget(fit):
    cmd, _, _ = fit
    counts = cmd.counts(joint.settings()["training"])
    assert counts["total_optimizer_steps"] == 13680
    assert counts["designer_decisions"] == counts["tester_decisions"] == 1658880
    assert counts["shared_games"] + counts["historical_games"] == 2488320
