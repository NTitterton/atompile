"""Identical matched starts, exact vocabulary denominator and self-play controls."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
tp = pytest.importorskip("nanollm.posttrain.turn_policy", exc_type=ModuleNotFoundError)


def fixture():
    gen = tp.generator(719, 0)
    cfg = json.loads(Path("configs/full-policy.json").read_bytes())
    cfg["batch"] = 8
    cfg["sft"]["epochs"] = 2
    cfg["rl"]["epochs"] = 2
    n = 24
    hidden = torch.randn((n, tp.ta.WIDTH), generator=gen).bfloat16().float()
    score = torch.randn((n, 120), generator=gen)
    z, o = score[:, : tp.ta.N], score[:, tp.ta.N :]
    x = tp.Inputs(hidden, z, o.logsumexp(-1), o.amax(-1))
    d = np.random.default_rng(1234).uniform(size=(n, tp.ta.N, 4))
    d[:, 0] = 0.0
    d[0] = 0.0
    return cfg, x, tp.Outcomes(d), score


def test_mass_and_reproducible_training():
    cfg, x, game, score = fixture()
    s = cfg["seeds"][0]
    # Creating and training a policy must not change a caller's random stream.
    start = torch.random.get_rng_state()

    def fit():
        m = tp.initialize(cfg, s, x.scale())
        assert sum(p.numel() for p in m.parameters()) == 189120
        assert torch.equal(x.logits(m), x.native)
        curve = list(tp.supervise(m, x, game, cfg, s))
        return m, curve

    m, c = fit()
    w, r = fit()
    assert c == r and all(torch.equal(v, w.state_dict()[k]) for k, v in m.state_dict().items())
    assert torch.equal(torch.random.get_rng_state(), start)
    assert not torch.equal(x.logits(m), x.native)
    assert torch.allclose(
        x.penalty(x.native, slice(None)), score.logsumexp(-1) - x.native.logsumexp(-1), atol=1e-6
    )
    assert c[-1]["loss"] < c[0]["loss"]
    prob, info = tp.forecast(m, x)
    assert 0 < info["legal_mass"] < 1
    assert tp.preferred(prob).shape == (24,)
    assert np.allclose(prob.sum(1), 1)
    assert c[-1]["updates"] == 3
    assert x.hidden.grad is None
    for duel in (True, False):
        n = copy.deepcopy(m)
        curves = list(tp.play(n, x, game, cfg, s, duel=duel))
        assert torch.equal(torch.random.get_rng_state(), start)
        assert not torch.equal(n.B, m.B)
        assert all(q["updates"] == 3 and q["samples"] == 384 for q in curves)
        assert sum(q["duels"] for q in curves) == (768 if duel else 0)
        assert all(
            0 < q["current_prompts"] < 24 if duel else q["current_prompts"] == 0 for q in curves
        )
        assert all(q["kl"] >= 0 and q["entropy"] > 0 for q in curves)
        assert all(torch.isfinite(v).all() for v in n.parameters())


@pytest.mark.parametrize("horizon", [4, 36])
def test_opponent_snapshot_and_independent_actor(horizon):
    cfg, x, game, _ = fixture()
    if horizon == 36:
        game = tp.Outcomes(np.tile(game.delivery, (1, 1, 9)))
    idx = torch.arange(len(x))
    logp = x.native.log_softmax(-1).requires_grad_()
    prior = torch.full_like(logp, -torch.inf, requires_grad=False)
    prior[:, 0] = 0

    def trial(current, duel=True):
        params = dict(cfg["rl"], current=current)
        return tp.draw(
            game, idx, logp, [prior], params, duel, tp.generator(185, 1), tp.generator(185, 2)
        )

    actor, reward, other, n = trial(0)
    assert n == 0 and (other == 0).all()
    assert not reward.requires_grad
    assert (reward >= 0).all()
    assert torch.equal(reward, -game.match(idx, other, actor))
    a, r, o, n = trial(1)
    assert torch.equal(a, actor) and not torch.equal(o, a)
    assert n == len(x) and not torch.equal(r, reward)
    a, r, o, n = trial(1, False)
    assert o is None and n == 0
    assert torch.equal(a, actor) and torch.equal(r, game.utility.gather(1, a))
    with pytest.raises(ValueError):
        game.match(idx, a[:1], a)


def test_rounding_ties_and_invalid_distributions():
    v = np.zeros((1, tp.ta.N))
    v[0, 1:3] = [0.5 - 1e-12, 0.5 + 1e-12]
    assert tp.preferred(v)[0] == 1
    with pytest.raises(ValueError):
        tp.preferred(v * 0.8)
    with pytest.raises(ValueError):
        tp.Outcomes(np.zeros((2, 75, 5)))


def test_portable_recipe(monkeypatch, tmp_path):
    import importlib

    from atompile.fetch import digest

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    portable = importlib.import_module("fit_turns")
    assert digest(Path("configs/full-policy.json")) == portable.CONFIG
    cfg, x, game, _ = fixture()
    expected = {
        "short.league": {"train": "short", "play": "short"},
        "short.sft": {"train": "short"},
        "short.transfer": {"train": "short", "play": "cycles"},
        "full.sft": {"train": "cycles"},
        "full.league": {"train": "cycles", "play": "cycles"},
        "full.direct": {"train": "cycles", "play": "cycles"},
    }
    assert {k: portable.syllabus(cfg, k) for k in portable.ARMS} == expected
    for invalid in (
        {"train": "cycles", "test": "cycles"},
        {"play": "cycles"},
        {"validation": "short"},
        {"train": "states"},
    ):
        with pytest.raises(ValueError):
            portable.prepared(None, invalid)
    states = {"train": x, "play": x}
    rows = list(portable.train(tmp_path, "full.league", cfg, states, dict.fromkeys(states, game)))
    assert [s for s, _, _ in rows] == cfg["seeds"]
    for s, log, m in rows:
        control = tp.initialize(cfg, s, x.scale())
        for k in states:
            assert digest(tmp_path / log[k]["file"]) == log[k]["sha256"]
            if k == "train":
                stages = tp.supervise(control, x, game, cfg, s)
            else:
                stages = tp.play(control, x, game, cfg, s, duel=True)
            assert list(stages) == log[k]["curve"]
        assert all(torch.equal(v, control.state_dict()[k]) for k, v in m.state_dict().items())
    predictions = portable.choices([m for _, _, m in rows], x)
    assert len(predictions) == len(x) and set(predictions) <= set(tp.ta.CODES)
