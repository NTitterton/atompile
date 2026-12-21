"""Field inputs preserve all coordinate controls until the new projection learns."""

import copy
import importlib
from dataclasses import replace

import numpy as np
import pytest

from nanollm.gears import cycle_exam

torch = pytest.importorskip("torch")
model = pytest.importorskip("nanollm.posttrain.field_policy", exc_type=ModuleNotFoundError)


@pytest.fixture
def design(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    fit = importlib.import_module("field_fit")
    cfg = fit.settings()
    cfg["optimization"].update(batch=8, epochs=2)
    rows = [{"prompt": r["prompt"]} for r in cycle_exam.questions()[:16]]
    h = torch.randn(16, 2880, generator=fit.base.game.generator(620, 1)).bfloat16().float()
    source = fit.source
    return fit, cfg, rows, h, source.check(source.DEST, source.REPORT)


def test_matched_geometry_ablation(design):
    fit, cfg, rows, hidden, fields = design
    base = fit.base.checks.settings()
    assert base["model"] == cfg["model"]
    results = {}
    for name, mode in cfg["variants"].items():
        h = hidden if mode["states"] else None
        x = model.Batch.read(rows, h, mode, fields)
        net = model.Network(cfg, name, 617)
        baseline = model.original.Network(base, "spatial" if h is not None else "geometry", 617)
        for key, weight in baseline.state_dict().items():
            assert torch.equal(weight, net.state_dict()[key])
        assert list(net.field.weight.shape) == [64, 60] and not net.field.weight.any()
        net.fit_scale(x)
        baseline.fit_scale(x)
        # Compare the trunk even with a nonzero output layer.
        with torch.no_grad():
            net.score[-1].weight.fill_(0.013)
            baseline.score[-1].weight.copy_(net.score[-1].weight)
        assert torch.equal(net.forecast(x), baseline.forecast(x))
        assert not torch.equal(x.field[:, 0], x.field[:, 1]) or mode["centroid"]
        if mode["centroid"]:
            assert torch.equal(x.field, x.field[:, 0:1].expand_as(x.field))
        with pytest.raises(ValueError):
            replace(x, field=x.field[:, :-1])
        with pytest.raises(ValueError):
            model.Batch.read(rows, None if mode["states"] else hidden, mode, fields)
        results[name] = x
    assert torch.equal(results["field"].field, results["contact"].field)
    assert not torch.equal(results["field"].field, results["mean"].field)


@pytest.mark.parametrize("name", ["field", "mean", "contact"])
def test_force_parameters_are_updated_by_each_fit(design, name):
    fit, cfg, rows, hidden, fields = design
    mode = cfg["variants"][name]
    batch = model.Batch.read(rows, hidden if mode["states"] else None, mode, fields)
    source = fit.base.game.Outcomes(np.random.default_rng(73).uniform(size=(len(batch), 75, 4)))
    teacher = model.Network(cfg, name, 617)
    previous = None
    for step in cfg["steps"]:
        net = teacher if step == "sft" else copy.deepcopy(teacher)
        start = net.field.weight.detach().clone()
        curve = list(model.original.train(net, batch, source, cfg, 617, step))
        assert len(curve) == 2 and not torch.equal(start, net.field.weight)
        assert torch.isfinite(net.forecast(batch)).all()
        if step == "sft":
            previous = teacher.field.weight.detach().clone()
        else:
            assert torch.equal(previous, start)
            assert curve[-1]["duels"] == len(batch) * cfg["optimization"]["group"] * (
                step == "league"
            )
            assert not torch.equal(net.forecast(batch), teacher.forecast(batch))


def test_disjoint_and_unrestricted_share_the_same_distribution(monkeypatch):
    from nanollm.gears import disjoint, turn_exam

    monkeypatch.syspath_prepend("scripts")
    code = importlib.import_module("field_choices")
    assert len(set(code.names())) == 60
    rows = turn_exam.questions()
    q = disjoint.questions()
    p = np.full((960, 75), 1 / 75, dtype=np.float64)
    p[:, -1] += 1e-13
    p[:, 0] -= 1e-13
    # The ten-decimal tie rule should still choose the first allowed position.
    main, choice = code.decisions(rows, {"field.league": p})
    assert not main["field.league"].any()
    assert [r["field.league"] for r in choice] == [r["codes"][0] for r in q]
    assert [r["id"] for r in choice] == [r["id"] for r in q]
    with pytest.raises(ValueError):
        code.decisions(rows[::-1], {"field.league": p})
    with pytest.raises(ValueError):
        code.decisions(rows, {"field.league": p[1:]})
    with pytest.raises(ValueError):
        code.decisions(rows, {"field.league": p * 0.999})
    for r in rows:
        r["cohort"] = "validation"
    assert code.decisions(rows, {"field.league": p})[1] is None
