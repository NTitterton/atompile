"""The fast network differs from the fixed-field control solely in those 60 inputs."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import cycle_exam, fast_command, fast_picker

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def observations():
    return fast_command.grid()


@pytest.mark.parametrize("variant", list(fast_picker.VARIANTS))
def test_action_scores_match_without_torch(monkeypatch, tmp_path, variant, observations):
    monkeypatch.syspath_prepend("scripts")
    import fast_choices as trial
    import fast_results as scoring
    import fit_coordinates as refit

    cfg = trial.fit.settings()
    cfg["optimization"].update(batch=8, epochs=1)
    arm = fast_picker.VARIANTS[variant]
    mode = cfg["variants"][variant]
    model = trial.fit.field.model
    source = trial.fit.field.settings()
    assert trial.fit.check_menu(Path("reports"))["motions"] == 147072
    assert len(scoring.names()) == 25
    rows = [{"prompt": r["prompt"]} for r in cycle_exam.questions()[:16]]
    states = None
    if mode["states"]:
        states = (
            torch.randn((16, 2880), generator=trial.fit.base.game.generator(194, 1))
            .bfloat16()
            .float()
        )
    x = model.Batch.read(rows, states, mode, observations)
    y = trial.fit.base.game.Outcomes(np.random.default_rng(962).uniform(size=(16, 75, 4)))
    nets = {}
    for seed in fast_picker.SEEDS:
        policy = model.Network(cfg, variant, seed)
        static = model.Network(source, arm, seed)
        for key, w in policy.state_dict().items():
            assert torch.equal(static.state_dict()[key], w)
        list(model.original.train(policy, x, y, cfg, seed, "sft"))
        for name in ("direct", "league"):
            agent = copy.deepcopy(policy)
            result = list(model.original.train(agent, x, y, cfg, seed, name))
            assert result[-1]["duels"] == (256 if name == "league" else 0)
            assert not torch.equal(agent.field.weight, policy.field.weight)
        nets[seed] = agent
    player, spec = trial.export(tmp_path, variant, "league", nets, observations)
    singles, chosen, delta = trial.choose(player, nets, rows, x)
    assert len(singles) == 3 and len(chosen) == 16 and delta <= 2e-5
    training = {"train": (x, y), "play": (x, y)}
    others, _ = refit.play(cfg, variant, training, {"train": "sft", "play": "league"})
    assert trial.combine(variant, others, observations).serialize() == player.serialize()
    path = tmp_path / spec["file"]
    with pytest.raises(ValueError):
        fast_picker.FastPicker.open(path, variant=variant, estimates=observations, sha256="0" * 64)
    with pytest.raises(ValueError):
        fast_picker.FastPicker.open(
            path,
            variant="fast" if variant == "fast_gpt" else "fast_gpt",
            estimates=observations,
            sha256=spec["sha256"],
        )
    with pytest.raises(ValueError):
        fast_picker.FastPicker.open(path, variant=variant, estimates=None, sha256=spec["sha256"])
    with pytest.raises(ValueError):
        trial.combine(variant, dict(reversed(list(nets.items()))), observations)


def test_only_fitting_roles_available(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import fast_fit
    import fit_coordinates as base

    source = type("Source", (), {"sha256": base.MACHINES})()
    assert base.syllabus(source, "fast", "league", "short") == dict(train="sft", play="league")
    with pytest.raises(ValueError):
        base.syllabus(source, "fast_gpt", "direct", "short")
    with pytest.raises(ValueError):
        base.syllabus(source, "fast", "league", "full")
    args = type("Args", (), {"stage": "short"})()
    with pytest.raises(ValueError, match="full-cycle"):
        fast_fit.plan(args)
