"""Saddle objective, information constraints and independent replay."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nanollm.workshop import one_tooth_audit as audit

f, g = audit.f, audit.g


@pytest.mark.parametrize("mode", g.MODES)
@pytest.mark.parametrize("duel", [False, True])
def test_two_player_gradient(mode, duel):
    n = 5
    rng = np.random.default_rng(78564)
    raw = rng.integers(0, 100_000_000_000, (n, 49, 8), dtype=np.int64)
    x = rng.standard_normal((n, 64)).astype(np.float32)
    frozen = rng.standard_normal(x.shape).astype(np.float32)
    prior = g.prior(mode, raw, 1)
    opp = rng.standard_normal((n, 8)).astype(np.float32) if duel else None
    q = torch.tensor(opp, requires_grad=True) if duel else None
    delta = torch.tensor(x, requires_grad=True)
    anchor = torch.tensor(frozen, requires_grad=True)
    z = f.logits(delta, torch.from_numpy(prior))
    np.testing.assert_array_equal(z.detach(), g.logits(x, prior))
    cfg = f.r.enc.settings()
    metrics = f.losses(z, torch.from_numpy(raw), f.logits(anchor, torch.from_numpy(prior)), q, cfg)
    cpu = g.loss_terms(raw, None, frozen, x, opp, prior, cfg)
    assert set(metrics) == set(cpu)
    for key, terms in metrics.items():
        np.testing.assert_allclose(terms.detach(), cpu[key], rtol=1e-11, atol=1e-12)
    metrics["loss"].sum().backward()
    assert anchor.grad is None and (q is None or q.grad is None)
    assert torch.isfinite(delta.grad).all() and delta.grad.abs().sum() > 0
    np.testing.assert_allclose(delta.grad.view(n, 16, 4).sum(2), 0, atol=1e-7)
    if duel:
        delta.grad = None
        metrics["tester_loss"].sum().backward()
        assert delta.grad is None and anchor.grad is None and q.grad.abs().sum() > 0


def test_common_cost_and_zero_deviation():
    # A per-request constant in the cost of every pose cancels exactly.
    cfg = f.r.enc.settings()
    y = torch.full((3, 49, 8), 2_000_000, dtype=torch.int64)
    z = torch.zeros(3, 49, dtype=torch.float64)
    q = torch.zeros(3, 8, dtype=torch.float32)
    assert all(torch.allclose(t, torch.zeros_like(t)) for t in f.losses(z, y, z, q, cfg).values())
    y[:, 1:, 0] += 4_000_000
    a = f.losses(z, y, z, q, cfg)
    b = f.losses(z, y + 100_000_000_000, z, q, cfg)
    for k, v in a.items():
        assert torch.equal(v, b[k])
    expected = 4_000_000 * 48 / 49 * 9 / 16 / (g.c.DENOM * g.SCALE)
    assert a["loss"][0].item() == pytest.approx(expected)


def test_invalid_game():
    small = torch.zeros((3, 64))
    with pytest.raises(ValueError):
        f.logits(small, small.double())
    with pytest.raises(ValueError):
        f.losses(small, small.long(), small, None, {})
    with pytest.raises(ValueError):
        audit.residual(np.ones((1, 8)), np.zeros((1, 64)))


def test_recorded_training_trace():
    # One batch per epoch with changing neutral scores.
    cfg = f.r.enc.settings()
    seed = f.r.SEEDS[0]
    n = cfg["batch"]
    lengths = torch.arange(17).repeat(n, 1)
    targets = np.zeros(n, dtype=np.int64)
    costs = np.zeros((n, 49, 8), dtype=np.int64)
    offset = np.zeros((n, 49))
    data = None, SimpleNamespace(lengths=lengths), None, targets, costs, offset
    records, trace = {}, {}
    for role in f.a.ARMS[:3]:
        pre = role == "supervised"
        duel = role == "league"
        epoch_count = cfg["supervised_epochs" if pre else "game_epochs"]
        records[role] = []
        for i in range(epoch_count):
            game_order = f.a.order(cfg, n, seed, i, pre)
            trace[f"{role}.epoch{i}"] = torch.full((n, 144 if duel else 136), float(i))
            note = dict(
                epoch=i + 1,
                updates=1,
                examples=n,
                tokens=n * 17,
                order=f.b.a.stamp(game_order.tolist()),
                norms=[0.0] * (1 + duel),
                loss=float(np.log(49)) if pre else 0.0,
            )
            if not pre:
                note.update(kl=0.0, reward=0.0)
            if duel:
                note.update(tester_loss=0.0, tester_kl=0.0)
            records[role].append(note)

    def replay():
        return audit.check_trace(data, seed, records, trace, np.zeros((n, 64)))

    assert replay()["steps"] == 16
    trace["league.epoch0"][1, 139] += 1
    with pytest.raises(ValueError, match="biased"):
        replay()
    trace["league.epoch0"][1, 139] -= 1
    records["direct"][-1]["loss"] = 0.11
    with pytest.raises(ValueError, match="Changed objective"):
        replay()


@pytest.mark.parametrize("mode", g.MODES)
def test_public_training(mode):
    path = f.REPORTS[mode]
    if not path.exists():
        pytest.skip("Awaiting full one-tooth training")
    history = f.fit.read(path)
    assert history["run"]["source"] == f.source()
    assert history["run"]["training"] == f.digest(f.labels.TRAIN)
    assert sum(k["steps"] for k in history["checks"].values()) == 3072
    assert max(k["max_mean_error"] for k in history["checks"].values()) < 1e-8
    assert len(history["training_metrics"]) == 13
