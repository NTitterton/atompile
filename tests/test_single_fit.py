"""Exercise one complete schedule and independently grade every objective on CPU."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nanollm.workshop import single_audit as audit

run = audit.run
s = run.task


class Tiny(torch.nn.Module):
    """A test fixture with observable ranks, never an experimental player."""

    def __init__(self):
        super().__init__()
        self.parameters_for_test = torch.nn.Parameter(torch.zeros(10))

    def trained(self):
        return [self.parameters_for_test]

    def forward(self, header, values, read):
        z = self.parameters_for_test[None, :] * values
        return z[:, 2:] if read == run.READ["tester"] else z[:, :2]


def example(i):
    parent = "3" * 64
    candidates = [
        [-1, [1, 3], 0, 261, 12, 300],
        [-1, [1, 5], 0, 261, 12, 1500 + i],
        [1, [7, 8], 30, 255, 42, 1800],
    ]
    if i % 3:
        candidates.append([1, [9, 10], 30, 255, 42, 1800])
    chains = sorted(candidates, key=lambda c: s.a.order(parent, c[0], c[1]))
    pairs = [[chains.index(x), chains.index(y)] for x in candidates[:2] for y in candidates[2:]]
    return dict(id=str(i), parent=parent, chains=chains, pairs=pairs, screen="+" * len(pairs))


def setup():
    rows = [example(i) for i in range(19)]
    panel = s.catalog(rows)
    data = dict(
        header=torch.zeros(1),
        tails=torch.randn(len(panel.labels), 10, generator=torch.Generator().manual_seed(234)),
    )
    bank = run.Bank.build(data, panel, "cpu")
    gains = [np.arange(len(r["pairs"]) * 16, dtype=int).reshape(-1, 16) * 100 - 2200 for r in rows]
    gains[0].fill(-1_000_001)
    games = run.game.pack(rows, gains, "cpu")
    return rows, gains, panel, bank, games


def test_aggregation():
    rows, _, panel, bank, _ = setup()
    m = bank.take(np.arange(len(rows)))
    x = bank.tails
    w = m.pressure(x[:, 2:], x[:, 2:] * 0.25)
    np.testing.assert_array_equal(w.numpy(), panel.adversary((x[:, 2:] * 0.75).numpy()))
    for name in s.BRANCHES:
        raw, base = x[:, :2], x[:, :2] * 0.25
        score = panel.project(s.policy(panel, name, raw.numpy(), base.numpy()))
        np.testing.assert_array_equal(run.project(bank, name, raw, base).numpy(), score)
        np.testing.assert_array_equal(m.center(raw, base, name).numpy(), score)
    with pytest.raises(ValueError):
        m.pressure(x, x)
    with pytest.raises(ValueError):
        m.center(x, x, "isolated")


@pytest.mark.parametrize("branch", s.BRANCHES)
def test_train_and_replay(branch):
    rows, gains, panel, bank, games = setup()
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
            reference = run.project(bank, branch, raw, run.score(fixed, bank, check, "design"))
    args = (rows, gains, seed, branch, history, trace, reference.numpy(), panel)
    report = audit.check_trace(*args)
    assert report["supervised_population"] == 18
    assert report["games"] == 12 * 19 and report["steps"] == 32 and report["max_mean_error"] < 1e-9
    trace["league.epoch0"][0, 0] += 0.001
    with pytest.raises(ValueError):
        audit.check_trace(*args)


def test_recorded_fit():
    if not run.FIT.exists():
        pytest.skip("Training receipt pending")
    d = json.loads(run.FIT.read_bytes())
    assert d["protocol"] == s.RULES and d["audit"] == run.digest(Path(audit.__file__))
    assert d["run"]["source"] == run.source()
    assert d["tokens"] == run.digest(run.enc.TOKENS)
    assert d["rows"] == 996 and len(d["checks"]) == 6
    assert all(c["steps"] == 1008 and c["max_mean_error"] <= 1e-9 for c in d["checks"].values())
    assert set(d["training_metrics"]) == {"base", "prior", *d["checks"]}
