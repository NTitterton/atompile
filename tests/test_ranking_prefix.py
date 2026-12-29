"""Round-trip grouped questions, exact padding and bounded cache verification."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from nanollm.workshop import ranking_prefix as p


class Codec:
    pad = 999

    def single(self, s):
        return ord(s)

    def render(self, text):
        return text + "!"

    def encode(self, text):
        q, suffix = text.split("!")
        return list(q.encode()[::4]) + list(suffix.encode())

    def prompt(self, text):
        return self.encode(self.render(text))


@pytest.fixture
def obs():
    a = p.k.read(p.Path("reports/regrow-start.json"))
    return [p.game.observe({**a["starts"][k], **x}) for k, x in a["initial"].items()]


def test_token_group(obs):
    codec = Codec()
    g = p.tokenize(obs, codec, "plain")
    assert g.ids.shape == (2, 6, 208)
    assert list(g.chunks()) == [slice(0, 2)]
    assert g.part(slice(0, 2)).shape == (12, 208)
    assert g.description["unique"] == 12 and g.description["bytes"] == 12 * 208 * 2880 * 2
    assert all(g.ids[i, j, n:].eq(999).all() for i in range(2) for j, n in enumerate(g.lengths[i]))
    for i, o in enumerate(obs):
        assert g.order[i].tolist() == p.rank.ordering(o)
    with pytest.raises(ValueError):
        p.tokenize([], codec, "plain")
    codec.single = lambda _: 0
    with pytest.raises(ValueError, match="vocabulary"):
        p.tokenize(obs, codec, "ranked")


def test_no_order_leak(obs):
    view = deepcopy(obs)
    for o in view:
        o["options"].reverse()

    def tokens(x, mode):
        return p.tokenize(x, Codec(), mode)

    for mode in p.rank.VIEWS:
        a, b = tokens(obs, mode), tokens(view, mode)
        assert torch.equal(a.ids, b.ids)
        assert torch.equal(a.lengths, b.lengths)
        np.testing.assert_array_equal(5 - a.order, b.order)
        assert a.description["inputs"] == b.description["inputs"]
        assert a.description["mapping"] != b.description["mapping"]
    assert tokens(obs, "plain").description["inputs"] != tokens(obs, "ranked").description["inputs"]


def test_width_and_boundary(obs):
    for fake in (lambda s: list(range(209)), lambda s: [77]):
        codec = Codec()
        codec.prompt = fake
        with pytest.raises(ValueError, match="token boundary"):
            p.tokenize(obs, codec, "plain")


def test_state_limit_and_integrity(monkeypatch, tmp_path):
    monkeypatch.setattr(p, "WIDTH", 3)
    monkeypatch.setattr(p, "DEPTH", 5)
    x = torch.arange(12 * 3 * 5, dtype=torch.bfloat16).reshape(12, 3, 5)
    p.validate(x, 2)
    for bad in (x.float(), x[:6], x[:, 1:], x * float("inf")):
        with pytest.raises(ValueError):
            p.validate(bad, 2)
    key = slice(0, 2)
    contents, receipt = p.filenames(tmp_path, key)
    p.save({"hidden": x}, contents)
    plan = dict(view="plain")
    batch = dict(menus=[0, 2], activations=p.fingerprint(x))
    meta = dict(input=p.expected(plan), batch=batch, file=p.digest(contents))
    p.atomic_json(receipt, meta)
    other, raw = p.stored(tmp_path, key, plan)
    assert torch.equal(x, other) and raw == batch
    with pytest.raises(ValueError):
        p.stored(tmp_path, key, dict(view="ranked"))
    batch["activations"] = "b" * 64
    p.atomic_json(receipt, meta)
    with pytest.raises(ValueError, match="activations"):
        p.stored(tmp_path, key, plan)


def test_chunks():
    dummy = p.Groups(torch.empty((996, 6, 3)), None, np.zeros((996, 6)), {})
    assert list(dummy.chunks()) == [slice(0, 498), slice(498, 996)]
    assert max(6 * (s.stop - s.start) * 208 * 2880 * 2 for s in dummy.chunks()) < p.LIMIT
