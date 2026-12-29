"""Exercise resumable inference, token accounting and replay on tiny CPU tensors."""

from copy import deepcopy

import pytest
import torch

from nanollm.workshop import regrow_players as g

m, r = g.m, g.r


class Codec:
    pad = 999

    def single(self, x):
        return ord(x)

    def render(self, q):
        return q + "!"

    def encode(self, text):
        q, last = text.split("!")
        return [len(q), sum(q.encode()) % 17] + list(map(ord, last))

    def prompt(self, q):
        return self.encode(self.render(q))


@pytest.fixture
def obs():
    plan = r.read(r.ROOT)
    return [m.game.observe({**plan["starts"][k], **plan["initial"][k]}) for k in m.STARTS]


class Tiny:
    codec = Codec()
    language = dict(vocabulary=list(map(ord, m.LETTERS + m.game.SECTORS)))
    calls = 0

    def query(self, obs, batch):
        self.calls += 1
        hidden = batch.ids[:, :2].to(torch.bfloat16).contiguous()
        logits = {
            k: torch.zeros(len(obs), 14 if k == "base" else 8 if k.endswith("-tester") else 6)
            for k in m.policies.PLAYERS
        }
        logits["base"][:, 6] = -1
        logits["2731504-league"][:, 3] = 0.5
        logits["2731504-tester"][:, 2] = 0.5
        return g.scores(obs, batch, logits), hidden


def test_crosscheck(obs):
    x = Tiny()
    batch = g.tokenize(obs, x.codec, x.language)
    rows, _ = x.query(obs, batch)
    assert len(rows) == 2 and rows[0]["tokens"] == 2
    for a, b in zip(obs, rows, strict=True):
        out = m.choices(a, b)
        assert out["2731504-league"]["letters"] == "D"
        assert out["2731504-league"]["tester"] == 0
    with pytest.raises(ValueError, match="vocabulary"):
        g.tokenize(obs, x.codec, dict(vocabulary=[]))


@pytest.fixture
def fake_disk(monkeypatch):
    calls = []

    def check(path, reserve, n):
        calls.append((path, reserve, n))

    monkeypatch.setattr(g.cache, "budget", check)
    return calls


def test_checkpoint_per_round(obs, tmp_path, fake_disk):
    net = Tiny()
    fresh = g.Requests(tmp_path, net, 15)
    first = fresh(1, obs[:1])
    assert len(fake_disk) == net.calls == 1
    with pytest.raises(ValueError):
        fresh(1, obs[1:])
    new = g.Requests(tmp_path, net, 15)
    assert new(1, obs[:1]) == first and net.calls == 1
    assert new.description() == fresh.description()
    new(3, obs[1:])
    assert len(fake_disk) == net.calls == 2
    altered = g.Requests(tmp_path, net, 15)
    with pytest.raises(ValueError):
        altered(1, obs[1:])
    with pytest.raises(ValueError):
        altered(3, obs[1:])


def trial(obs, folder):
    net = Tiny()
    use = g.Requests(folder, net, 20)
    inv = {}
    for j, xx in enumerate(obs):
        inv[m.question(xx)] = use(j + 1, [xx])[0]
    log = dict(queries=inv, batches=[dict(turn=i + 1, questions=[k]) for i, k in enumerate(inv)])
    rec = dict(history=r.q.fingerprint(log), decoder=use.description())
    return net, log, rec


def test_concat_replay(obs, tmp_path, fake_disk):
    net, log, rec = trial(obs, tmp_path)
    report = g.repeat(net, log, rec, obs)
    assert report["chain"] == rec["decoder"]["chain"] and net.calls == 3
    assert report["logits"] == 184 and report["restricted_choices"] == 26
    assert report["inputs"]["tokens"] == 4
    h = deepcopy(log)
    h["queries"][m.question(obs[0])]["logits"]["base"][1] = -0.125
    with pytest.raises(ValueError, match="logit"):
        g.repeat(net, h, rec, obs)
    d = deepcopy(rec)
    d["decoder"]["batches"][1]["activations"] = "0" * 64
    with pytest.raises(ValueError, match="activations"):
        g.repeat(net, log, d, obs)


def test_cpu_chain_rejects_drift(obs, tmp_path, fake_disk):
    net, log, rec = trial(obs, tmp_path)
    assert g.inspect(log, obs, rec["decoder"], net.codec, net.language) == rec["decoder"]["chain"]
    for kind in ("token", "source", "order", "chain"):
        h = deepcopy(log)
        d = deepcopy(rec["decoder"])
        if kind == "token":
            h["queries"][m.question(obs[1])]["tokens"] += 1
        elif kind == "source":
            d["language"]["other"] = 1
        elif kind == "order":
            h["batches"].reverse()
        else:
            d["chain"] = "0" * 64
        with pytest.raises(ValueError):
            g.inspect(h, obs, d, net.codec, net.language)
