"""Exercise both reply objectives without loading a language model."""

import importlib

import numpy as np
import pytest

pytest.importorskip("torch")
r = importlib.import_module("nanollm.workshop.reply_designer")
a = r.moves


@pytest.mark.parametrize("view", a.MODES)
@pytest.mark.parametrize("policy", a.ROLES)
def test_decision(view, policy):
    seed = a.SEEDS[1]
    key = a.key(view, seed, policy)
    p = r.api.q.Feedback("0" * 16, 2, np.zeros((16, 4, 8), dtype=np.int64))
    raw = {k: np.zeros(width, dtype="<f4") for k, width in a.columns(view).items()}
    raw["base"][55] = 300
    raw[key][55] = 299
    raw[key][83] = 200
    task = r.api.REQUESTS[-1]
    value = r.describe(task, p, policy, seed, raw, view)
    d = value["decision"]
    assert d["action"] == 83 and d["start"] == 3 and d["code"] == 12
    assert d["policy"] == policy and "tester" not in d
    assert value["view"] == view and value["request"] == dict(site=63, band=14)
    values = {view: {k: np.broadcast_to(x, (a.N, len(x))) for k, x in raw.items()}}
    picks = dict(actions={key: [83] * a.N}, words={key: [d["word"]] * a.N})
    args = ({"picks": picks}, values, [p] * a.N, policy, seed, a.N - 1, view)
    assert r.recorded(*args) == dict(index=a.N - 1, trained=view, **value)
    picks["actions"][key][-1] = 0
    with pytest.raises(ValueError, match="recorded"):
        r.recorded(*args)
    with pytest.raises(ValueError):
        r.describe(task, p, "league", seed, raw, view)


def test_single_uses_matching_role(monkeypatch):
    seed = a.SEEDS[0]

    def original(*args):
        assert args[6] == "direct" and args[7] == seed
        assert args[8](seed, "direct") == (seed, "floor")
        with pytest.raises(ValueError):
            args[8](a.SEEDS[-1], "direct")
        return dict(decision=dict(policy="direct"))

    monkeypatch.setattr(r.original, "single", original)
    out = r.single(None, None, None, 0, None, None, "floor", seed, lambda *x: x, None, "plain")
    assert out["decision"]["policy"] == "floor"
