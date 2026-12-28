"""CPU checks for two independent language players without loading any model."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from nanollm.rival import game
from nanollm.workshop import shim_audit as replay
from nanollm.workshop import shim_fit as fit


def fixture(n=34):
    bits = np.random.default_rng(1337).integers(0, 2, (n, 6, 8), dtype=np.uint8)
    bits[0] = 0
    bits[1, 0] = bits[1, 1] = 1
    return bits


def records(bits):
    return [[dict(passed=v.tolist()) for v in row] for row in bits]


def test_target_and_cells():
    b = fixture()
    assert np.array_equal(fit.verdicts(records(b)), b)
    m = fit.payoffs(torch.from_numpy(b))
    assert np.array_equal(16 * m.mean(2).numpy(), replay.units(b))
    assert m[1, 0].tolist() == [1.0] * 8
    assert fit.teacher(m)[1].tolist() == [0.5, 0.5, 0, 0, 0, 0]
    assert fit.teacher(m)[0].tolist() == pytest.approx([1 / 6] * 6)
    b[0, 1, 7] = 2
    with pytest.raises(ValueError):
        fit.verdicts(records(b))
    with pytest.raises(ValueError):
        fit.payoffs(torch.from_numpy(b))


def test_zero_sum_and_gradients():
    bits = fixture()
    # A passes all eight, B passes one, others never pass.
    bits[:] = 0
    bits[:, 0] = 1
    bits[:, 1, 0] = 1
    m = fit.payoffs(torch.from_numpy(bits))
    z = torch.zeros((len(m), 6), requires_grad=True)
    q = torch.zeros((len(m), 8), requires_grad=True)
    prior = z.detach().clone().requires_grad_()
    terms = fit.objectives(z, m, prior, q)
    assert terms["reward"][0].item() == pytest.approx(17 / 96)
    assert terms["kl"][0].item() == 0
    assert terms["tester_kl"][0].item() == 0
    terms["loss"].sum().backward()
    assert q.grad is None and prior.grad is None
    assert z.grad[0, 0] < z.grad[0, 1] < z.grad[0, 2]
    z.grad = None
    terms["tester_loss"].sum().backward()
    assert z.grad is None
    # Minimizing loss should push the tester away from the easy first start.
    assert q.grad[0, 0] > 0 and torch.all(q.grad[:, 1:] < 0)
    with pytest.raises(ValueError):
        fit.objectives(z[:, 1:], m, prior, q)


def test_signal_and_order():
    b = fixture()
    cfg = fit.shims.settings()["fit"]
    seed = cfg["seeds"][0]
    a = fit.batches(b, seed, 0, True)
    c = fit.batches(b, seed, 0, False)
    assert set(np.concatenate(a)) == set(np.flatnonzero(np.ptp(b.sum(-1), axis=1)))
    assert sorted(np.concatenate(c)) == list(range(len(b)))
    assert not np.array_equal(np.concatenate(c), np.concatenate(fit.batches(b, seed, 1, False)))
    with pytest.raises(ValueError):
        fit.batches(b[:1], seed, 0, True)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(7, 14, bias=False)
        nn.init.zeros_(self.head.weight)

    def trained(self):
        return list(self.parameters())

    def forward(self, x, lengths):
        return self.head(x)


def test_trace_checks():
    torch.manual_seed(17)
    bits = fixture()
    seed = fit.shims.settings()["fit"]["seeds"][0]
    states = fit.States(torch.randn(len(bits), 7), torch.arange(len(bits)) + 9)

    def check():
        pass

    model = Tiny()
    anchor = None
    history, trace = {}, {}
    for phase in fit.POLICIES[:3]:
        duel = phase == "league"
        target = deepcopy(model) if anchor is not None else model
        result, records = fit.optimize(
            target,
            states,
            bits,
            seed,
            phase,
            check,
            anchor=anchor,
            opponent=Tiny() if duel else None,
            base=Tiny() if duel else None,
        )
        trace.update({phase + "." + k: v for k, v in records.items()})
        history[phase] = result
        if anchor is None:
            anchor = model(states.x, states.lengths)[:, :6].detach()
    args = bits, seed, history, trace, anchor.numpy(), states.lengths.numpy()
    checked = replay.check_trace(*args)
    assert checked["max_mean_error"] < 1e-6
    assert checked["games"] == len(bits) * 12
    trace["league.epoch0"][0, 6] = 1.0
    with pytest.raises(ValueError, match="Branches"):
        replay.check_trace(*args)
    trace["league.epoch0"][0, 6] = 0.0
    history["direct"][0]["kl"] += 0.2
    with pytest.raises(ValueError, match="objective"):
        replay.check_trace(*args)


def test_training_controls_and_first_ties():
    train = game.draw(388, count=64)
    test = game.draw(348, count=4)
    bits = np.zeros((64, 6, 8), dtype=np.uint8)
    bits[:, 1:3, :5] = 1
    bits[:, 5] = 1
    output = replay.controls(records(bits), train, test)
    assert output == dict(fixed=[1] * 4, adjusted=[5] * 4, best=[5] * 4, neighbors=[5] * 4)
    ties = records(np.zeros_like(bits))
    assert replay.controls(ties, train, test)["neighbors"] == [0] * 4
    with pytest.raises(ValueError):
        replay.controls(ties, train[:32], test)
    train = [game.Installation(i % 8, 0, 0, 0, 0, 0) for i in range(64)]
    bits[:32, 5] = 0
    assert replay.controls(records(bits), train, test)["neighbors"] == [1] * 4


def test_decisions_subtract_common_frozen_scores():
    data = {"base": torch.zeros((2, 14))}
    data["base"][:, 6] = 7
    data["base"][:, 2] = 1
    for seed in fit.shims.settings()["fit"]["seeds"]:
        for k in fit.POLICIES:
            x = torch.zeros((2, 8 if k == "tester" else 6))
            if k == "tester":
                x[:, 0] = 6
            data[fit.name(seed, k)] = x
    _, out = replay.decisions(data, 2)
    assert out["base"] == [2, 2]
    assert out[fit.name(seed, "tester")] == [1, 1]
    assert out[fit.name(seed, "direct")] == [0, 0]
    data["base"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Invalid policy"):
        replay.decisions(data, 2)
    del data["base"]
    with pytest.raises(ValueError, match="Missing"):
        replay.decisions(data, 2)


def test_scores_keep_seeds_and_sites_paired():
    from nanollm.workshop import shim_match as match

    bits = fixture(7)
    table = match.score_matrix(bits)
    assert np.array_equal(table * 16, replay.units(bits))
    q = np.full((3, 7, 8), 1 / 8)
    ix = np.array([[0, 1, 0, 2, 5, 5, 4], [2, 2, 4, 3, 4, 5, 5], [5, 0, 1, 4, 3, 2, 0]])
    slow = [np.mean([table[i, j] for i, j in enumerate(row)]) for row in ix]
    work = np.zeros_like(table)
    result, sites, complete, gain = match.summarize(bits, work, q, ix)
    assert np.mean(slow) == pytest.approx(result["score"])
    assert result["tester"]["mixed_score"] == pytest.approx(result["score"])
    assert np.mean(sites) == pytest.approx(np.mean(slow))
    assert complete.sum() * 3 == pytest.approx(sum(result["complete"]))
    expected = np.mean([table[i, j] for i in range(7) for j in ix.ravel()])
    assert result["uniform_reassignment"] == pytest.approx(expected)
    assert gain.mean() == pytest.approx(np.mean(slow) - expected)
    with pytest.raises(ValueError):
        match.summarize(bits, work, q, ix[:2])
    forced = match.interval(sites, np.array([[0] * 7, [0] * 7]))
    assert forced["low"] == pytest.approx(sites[0])
    assert forced["high"] == pytest.approx(sites[0])
    assert forced["mean"] == pytest.approx(result["score"])
    with pytest.raises(ValueError, match="installation"):
        match.interval(ix, np.ones((2, 21), dtype=int))


def test_blind_repeat_and_alternate():
    from nanollm.workshop import shim_match as match

    n = fit.shims.schedule("test")["count"]
    scores = {"base": torch.zeros((n, 14))}
    for seed in fit.shims.settings()["fit"]["seeds"]:
        for i, k in enumerate(fit.POLICIES):
            z = torch.zeros((n, 8 if k == "tester" else 6))
            z[:, i] = 1
            scores[fit.name(seed, k)] = z
    a, b = replay.decisions(scores, n)
    doc = dict(
        scores=dict(logits=a, choices=b),
        controls={k: [0] * n for k in ("fixed", "adjusted", "best", "neighbors")},
    )
    doc["alternate"] = deepcopy(doc["scores"])
    bits = np.zeros((32, 6, 8), dtype=np.uint8)
    bits[:, 2, :] = 1
    stats = match.analyze(doc, "refine", records_with_work(bits))
    assert stats["results"]["league"]["complete"] == [32, 32, 32]
    assert stats["results"]["supervised"]["complete"] == [0, 0, 0]
    assert stats["paired"]["league-supervised"]["score"] == {"mean": 1.0, "low": 1.0, "high": 1.0}
    assert stats["references"]["uniform"] == pytest.approx(1 / 6)
    assert stats["alternate"]["league"]["changes"] == 0
    k = fit.name(seed, "league")
    doc["alternate"]["choices"][k][0] = 3
    with pytest.raises(ValueError, match="Changed choice"):
        match.analyze(doc, "refine", records_with_work(bits))
    doc["alternate"]["logits"][k][0][3] = 2
    stats = match.analyze(doc, "refine", records_with_work(bits))
    assert stats["alternate"]["league"]["changes"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        match.analyze(doc, "test", records_with_work(bits))


def records_with_work(bits):
    return [[dict(passed=v.tolist(), work=0.0) for v in row] for row in bits]
