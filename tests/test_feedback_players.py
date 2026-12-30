"""Check replays, training provenance and presentation isolation before grading."""

import copy
import importlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

p = importlib.import_module("nanollm.workshop.feedback_players")
m = p.moves


def test_two_views_two_runs():
    plan = {"rule": 123}
    prompts = {k: {"prompt": k} for k in m.VIEWS}

    def run(k):
        return dict(
            plan=plan,
            prompt=k,
            prefix=dict(plan=prompts[k], sha256=k, torch="t", cuda="c"),
            scores=k,
        )

    runs = {k: [run(k), run(k)] for k in m.VIEWS}
    p.validate_runs(runs, plan, prompts)
    for key in ("sha256", "cuda", "torch", "plan"):
        bad = copy.deepcopy(runs)
        bad["informed"][0]["prefix"][key] = "wrong"
        with pytest.raises(ValueError, match="Changed"):
            p.validate_runs(bad, plan, prompts)
    bad = copy.deepcopy(runs)
    for x in bad["plain"]:
        x["prefix"]["sha256"] = "informed"
    with pytest.raises(ValueError, match="Duplicated"):
        p.validate_runs(bad, plan, prompts)
    with pytest.raises(ValueError, match="Incomplete"):
        p.validate_runs({"plain": runs["plain"]}, plan, prompts)
    bad = copy.deepcopy(runs)
    bad["plain"][1]["scores"] = "other"
    with pytest.raises(ValueError, match="Changed"):
        p.validate_runs(bad, plan, prompts)


def test_decode_unchanged_on_cpu():
    n = 2
    probe = m.g.q.Feedback("0" * 16, 2, np.zeros((16, 4, 8), dtype=np.int64))
    obs = [probe] * n
    refs = m.g.game.requests("train")
    library = refs, [probe.draft] * len(refs), np.broadcast_to(np.int64(0), (len(refs), 432, 8))
    rng = np.random.default_rng(29)
    arrays = {
        v: {k: rng.standard_normal((n, s), dtype=np.float32) for k, s in m.columns(v).items()}
        for v in m.VIEWS
    }
    blocked = p.b.t.excluded()
    picks = m.decode(arrays, obs, blocked, library, requests=m.api.REQUESTS[:n])
    assert p.cross_check(arrays, obs, picks)
    name = m.DESIGNERS[-1]
    picks["actions"][name][0] = (1 + picks["actions"][name][0]) % 432
    with pytest.raises(ValueError, match="disagrees"):
        p.cross_check(arrays, obs, picks)


def test_all_score_heads_use_the_matched_reference(monkeypatch):
    class Model:
        def __init__(self, net, codec):
            self.y = 1

        def use(self, value):
            self.y = value

    monkeypatch.setattr(p.f, "Player", Model)
    calls = []

    def score(net, model, states, check):
        calls.append(model.y)
        return torch.full((len(states), 440), float(model.y), dtype=torch.float32), None

    monkeypatch.setattr(p.fit, "score", score)
    monkeypatch.setattr(m, "N", 3)
    # The stored signature enforces all 960 rows by default.
    sig = m.signature
    monkeypatch.setattr(m, "signature", lambda x, k: sig(x, k, 3))
    loaders = {"informed": lambda seed, role: 7, "plain": lambda seed, role: 3}
    out = p.play(None, None, [0, 1, 2], lambda **kw: None, loaders, "informed")
    assert calls == [1] + [3] * 12 + [7] * 12
    assert len(out) == 25 and out["base"].shape == (3, 440)
    for name, v in out.items():
        if name != "base":
            assert v.shape == (3, 8 if "tester" in name else 432)
            assert (v == (7 if name.startswith("informed/") else 3)).all()


def test_published_picks():
    if not p.PICKS.exists():
        pytest.skip("Waiting for both model passes")
    data = p.b.sweep.verify_file(p.PICKS, p.digest(p.PICKS))
    records, plan, prompts = p.sealed(data["models"], data["tokens"])
    assert set(records) == set(m.VIEWS)
    assert all(v == data[k] for k, v in plan.items())
    p.validate_runs(data["runs"], plan, prompts)
    assert len(m.validated(data["picks"])) == 12
    assert data["picks"]["logits"] == 15_866_880
