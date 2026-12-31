"""Training identity, group padding and recovery of past submissions."""

import json

import pytest
import torch

from nanollm.workshop import repair_order as p

t, x = p.t, p.x


def test_two_distinct_fits():
    old, new = p.sealed()
    assert new["previous_fit"] == t.pin(p.r.earlier.FIT)
    assert new["run"]["prefix_plan"] == old["run"]["prefix_plan"]
    assert new["training"] == old["training"]
    assert all(
        old["run"]["seeds"][str(seed)]["files"]["league.safetensors"]
        != new["run"]["seeds"][str(seed)]["files"]["league.safetensors"]
        for seed in p.order.SEEDS
    )
    assert p.source()[p.__name__] == p.digest(p.Path(p.__file__))


@pytest.mark.parametrize("n", [1, 4, 15, 16, 17, 30, 32, 37, 127])
def test_pad_by_row(n):
    texts = [f"prompt-{i}" for i in range(n)]
    info = dict(
        unique=n, longest=357, shortest=357, prompts=p.a.stamp(texts), bytes=n * 100, rows=n
    )
    ids = torch.arange(n * p.enc.old.WIDTH).view(n, -1)
    at = torch.arange(n * p.enc.old.QUERY).view(n, -1)
    batch = p.enc.old.prefix.Inputs(ids, at, info)
    copy = p.pad(batch, texts)
    assert copy.description["unique"] == n
    total = ((n + 15) // 16) * 16
    assert copy.description["rows"] == total
    assert copy.description["bytes"] == 100 * total
    assert torch.equal(copy.ids[:n], ids) and torch.equal(copy.lengths[:n], at)
    if n != total:
        assert copy.ids[n:].eq(ids[total - 16]).all()
        assert copy.lengths[n:].eq(at[total - 16]).all()
    info["shortest"] -= 1
    with pytest.raises(ValueError):
        p.pad(batch, texts)


def test_scores_ignore_padding(monkeypatch):
    class Player:
        def __init__(self, net, codec):
            self.value = 0

        def use(self, value):
            self.value = value

    used = []

    def mock_score(net, player, states, check):
        used.append(player.value)
        buffer = torch.arange(len(states) * 72, dtype=torch.float32).reshape(len(states), 72)
        return buffer + player.value, None

    monkeypatch.setattr(p.r, "Player", Player)
    monkeypatch.setattr(p.fit, "score", mock_score)
    n = 23

    def load(k):
        def select(seed, role):
            return p.order.SCORES.index(f"{k}-{role}-{seed}")

        return select

    loads = {k: load(k) for k in ("old", "new")}
    results = p.evaluate(None, None, range(32), lambda force: None, loads, n)
    assert used == list(range(16))
    for i, k in enumerate(p.order.SCORES):
        width = 72 if not i else 8 if "tester" in k else 64
        assert results[k].shape == (23, width)
        assert results[k][-1, 0].item() == i + 22 * 72 + (64 if width == 8 else 0)
    with pytest.raises(ValueError):
        p.evaluate(None, None, range(17), lambda force: None, loads, 16)


@pytest.mark.parametrize("j", x.ROUNDS)
def test_each_round(j):
    if not x.nominal(j, True).exists():
        pytest.skip("Waiting for this proposal set")
    state = t.resume(t.pin(x.PLAN), j - 1, t.pin(x.nominal(j - 1)))
    identity, texts = t.transaction(state, j)
    old = set(state.rankings)
    job = t.submitted(state, j, t.pin(x.nominal(j, True)))
    assert job == json.loads(x.nominal(j, True).read_bytes())
    assert len(job["runs"]) == (2 if texts else 0)
    assert set(job["words"]).isdisjoint(old)
    assert set(state.rankings) == old | set(job["words"])
    assert job["stats"]["logits"] == len(texts) * 864
    assert all(len(v) == x.N for v in job["choices"].values())
    assert job["new"] == sorted(set(job["new"]) - set(state.seen))
    assert not old or j > 1
    training = p.sealed()[1]
    for run in job["runs"]:
        p.context_ok(run["prefix"]["plan"], identity, texts, training)
        assert run["source"] == p.source()
        assert run["raw"] == job["payload"]
