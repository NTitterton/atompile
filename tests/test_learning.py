import numpy as np
import pytest
import torch

from nanollm.catalog import VALIDATION, choices
from nanollm.evaluation import best_of, exact_random
from nanollm.geometry import Tube
from nanollm.mechanics import Metrics
from nanollm.policy import N_INPUT, Policy
from nanollm.training import League, fit, prepare


def mini(tube):
    items = list(choices(tube))[:8]
    fx = torch.rand(len(items), N_INPUT)
    ys = [Metrics(i + 1.0, 0.1 * i, 0.2, 2.0, 1.0, 0.1 * i) for i in range(len(items))]
    return League.build(items, fx, ys)


def test_model_roundtrip_and_short_training(tmp_path):
    torch.manual_seed(42)
    train = mini(Tube("A", 5, 17))
    val = mini(Tube.parse(sorted(VALIDATION)[0]))
    model = fit(np.arange(6.0), train, val, tmp_path, epochs=2, rounds=2)
    after = Policy.load(tmp_path / "model.safetensors")
    before = Policy.load(tmp_path / "supervised.safetensors")
    assert all(torch.isfinite(p).all() for p in after.parameters())
    assert torch.equal(val.logits(model), val.logits(after))
    assert not torch.equal(val.logits(before), val.logits(after))
    assert torch.equal(after.coeff, before.coeff)


def test_comparisons_are_budget_matched():
    league = mini(Tube("Z", 12, 11))
    random_all = exact_random(league, 8)
    assert random_all["expected_mean_rank"] == 1.0
    assert random_all["expected_feasible_fraction"] == 1.0
    assert (
        exact_random(league, 5)["expected_feasible_fraction"]
        > exact_random(league, 1)["expected_feasible_fraction"]
    )
    order = league.value.argsort(1)
    assert league.summary(best_of(league, order, 8))["optimal"] == len(league.briefs)


def test_guard_against_leaks(monkeypatch):
    monkeypatch.setattr("nanollm.training.bases", lambda *a: None)
    held = next(choices(Tube("A", 8, 17)))
    with pytest.raises(ValueError, match="Non-training"):
        prepare({held: None}, {})
