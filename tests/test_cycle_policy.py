"""Controlled full-cycle policy experiments, including objective and observation isolation."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cp = pytest.importorskip("nanollm.posttrain.cycle_policy", exc_type=ModuleNotFoundError)


@pytest.fixture
def study():
    cfg = json.loads(Path("configs/cycle-league.json").read_bytes())["training"]
    weights = json.loads(Path("reports/portfolio-choices.json").read_bytes())["weights"]
    data = json.loads(Path("examples/drive/cycle-play.json").read_bytes())["episode"]
    from nanollm.gears.cycle_game import ProposalSet, delivery

    x = ProposalSet.from_row(data)
    h = torch.randn((12, cp.WIDTH), generator=cp.generator(61, 0))
    obs = cp.Observations.from_views([x] * len(h), h)
    y = np.asarray([np.roll(delivery(data), i, axis=0) for i in range(len(h))])
    return dict(cfg, batch=4, epochs=2), weights, obs, y


def test_controls_and_frozen_initialization(study):
    cfg, weights, x, y = study
    a, b, c = [cp.Policy(name, cfg, weights, 617) for name in cfg["branches"]]
    copies = torch.tensor([[0.2, 0.2, 0.2, 0.2, 0.2]], dtype=cp.DTYPE).log().expand_as(x.logp)
    with torch.no_grad():
        z = a.prepare(x, fit=True)
        assert torch.equal(a(z), b(b.prepare(x, fit=True)))
        assert torch.allclose(c(c.prepare(x, fit=True)), x.logp.log_softmax(1))
        assert torch.equal(a.state_model[0].weight, c.state_model[0].weight)
        assert not a.state_model[-1].weight.any()
        with pytest.raises(ValueError, match="only be fitted once"):
            a.prepare(x, fit=True)
        with pytest.raises(ValueError, match="Missing GPT"):
            a.prepare(replace(x, hidden=None))
        c.state_model[-1].weight.normal_()
        b.network[-1].weight.normal_()
        assert torch.equal(c(c.prepare(x)), c(c.prepare(replace(x, short=x.short + 4))))
        assert torch.equal(b(b.prepare(x)), b(b.prepare(replace(x, logp=copies, hidden=None))))
        perm = [4, 0, 1, 3, 2]
        shuffled = replace(x, logp=copies, codes=x.codes[:, perm], short=x.short[:, perm])
        assert torch.allclose(b(b.prepare(x))[:, perm], b(b.prepare(shuffled)))
        assert torch.allclose(
            c(c.prepare(replace(x, logp=copies)))[:, perm], c(c.prepare(shuffled))
        )
        assert sum(p.numel() for p in a.parameters()) == 49872
        assert sum(p.numel() for p in b.parameters()) == 2496
        assert sum(p.numel() for p in c.parameters()) == 47280


def test_group_rewards_and_independent_streams(study):
    cfg, weights, x, y = study
    f = cp.Feedback(y, cfg)
    ids = torch.arange(len(x))
    raw = x.logp.clone().requires_grad_(True)
    policy = raw.log_softmax(1)
    left, score, opponents, online = f.sample(
        "duel", ids, policy, [policy.detach()], cp.generator(3, 0), cp.generator(3, 1)
    )
    sampled, own, other, _ = f.sample(
        "direct", ids, policy, [], cp.generator(3, 0), cp.generator(3, 1)
    )
    assert torch.equal(sampled, left) and not score.requires_grad and other is None
    assert 0 < online < len(x)
    assert score.shape == own.shape == (len(ids), 16)
    exact = f.duel[ids[:, None], left, opponents]
    assert torch.equal(score, exact) and torch.equal(own, f.value[ids[:, None], left])
    assert torch.equal(score, -f.duel[ids[:, None], opponents, left])
    assert (left == opponents).any() and (score[left == opponents] == 0).all()


def test_repeat_fits_and_direct_control(study):
    cfg, weights, x, y = study

    def train(mode):
        model = cp.Policy("joint", cfg, weights, 1279)
        report = list(cp.run(model, x, cp.Feedback(y, cfg), mode, 1279))
        assert model.network[-1].weight.abs().max() > 0
        assert model.state_model[-1].weight.abs().max() > 0
        assert sum(r["updates"] for r in report) == 6
        assert sum(r["duels"] for r in report) == (384 if mode == "duel" else 0)
        assert all(r["loss"] == pytest.approx(r["loss"]) for r in report)
        return model(model.prepare(x)).detach(), report

    p, r = train("duel")
    torch.rand(13)
    again, t = train("duel")
    assert r == t and torch.equal(p, again)
    assert not torch.allclose(p, train("direct")[0])
    assert not torch.allclose(p, train("imitate")[0])


def test_aggregate_probabilities_without_a_seed_search():
    p = [0.1, 0.6, 0.1, 0.1, 0.1]
    q = [0.4, 0.25, 0.15, 0.1, 0.1]
    assert cp.combine([[p], [q], [q]]).tolist() == [1]
    r = [0.2 - 1e-12, 0.2 + 1e-12, 0.2, 0.2, 0.2]
    assert cp.combine([[r]]).tolist() == [0]
    for bad in [[[p[:4]]], [[np.ones(5)]], [[np.full(5, np.nan)]]]:
        with pytest.raises(ValueError, match="probabilities"):
            cp.combine(bad)


def test_locked_menu_results_on_tiny_portable_game(study, monkeypatch):
    import importlib

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    analysis = importlib.import_module("league_results")
    cfg, _, _, _ = study
    demo = json.loads(Path("examples/drive/cycle-play.json").read_bytes())["episode"]
    spec = json.loads(Path("configs/cycle-league.json").read_bytes())["test"]
    control = json.loads(Path("configs/shortlist.json").read_bytes())["test"]
    control.update(take=1, cells=1)
    key = demo["id"]
    codes = [p["code"] for p in demo["proposals"]]
    choices = {
        f"{group}.rank{i + 1}": code for group in ("v1", "uniform") for i, code in enumerate(codes)
    }
    for p in control["pools"]:
        for i, k in enumerate(control["rules"]):
            choices[f"{p}.{k}"] = codes[i]
    request = dict(id=key, slot=0, moves=codes, choices=choices, brief=json.loads(demo["details"]))
    data = dict(requests=[request], settings=dict(test=control))
    prob = {
        f"{k}.{o}.{s}": [[1.0, 0.0, 0.0, 0.0, 0.0]]
        for k, o in analysis.learner.variants(cfg)
        for s in cfg["seeds"]
    }
    policy = analysis.learner.select({key: request}, prob, cfg)
    assert len(policy[key]) == 36 and set(policy[key].values()) == {codes[0]}
    observed = {}
    for row in demo["proposals"]:
        readings = {t["condition"]: dict(t, status="completed") for t in row["trials"]}
        readings["half_step"] = readings["nominal"]
        observed[key, row["code"]] = readings
    r = analysis.summary(data, policy, observed, spec)
    assert r["requests"] == 1
    assert len(r["summary"]) == 40 and len(r["secondary"]) == 7
    assert r["summary"]["joint.duel"]["short_checks"] == 180
    assert r["summary"]["prompt.direct"]["short_checks"] == 0
    assert r["summary"]["screen.duel.617"]["fine_flips"] == 0
    assert r["summary"]["joint.duel"]["worst_delivery"] == 0
    assert r["primary"]["changes"] == 1
    assert r["primary"]["overall"]["left"]["passed"] == 3
    assert r["primary"]["overall"]["right"]["passed"] == 2
    assert r["primary"]["percentiles"] == pytest.approx([r["primary"]["overall"]["difference"]] * 2)
    assert r["secondary"][-1]["overall"]["difference"] == 0
    policy[key]["joint.duel"] = "000"
    with pytest.raises(ValueError, match="outside fixed proposals"):
        analysis.summary(data, policy, observed, spec)
