"""Causal fanout with both local and full attention, including a short final block."""

import pytest
import torch

from nanollm.workshop import single_prefix as p


class Weights:
    class config:
        hidden_size = 8

    @staticmethod
    def rotary(x, pos):
        return (pos, pos)


class Layer:
    def __init__(self, which, window):
        self.which = which
        self.sliding_window = window
        self.self_attn = self

    def __call__(self, x, attention_mask, position_embeddings, position_ids, cache, use_cache):
        pos = position_ids[..., None].to(x) * 0.05
        q = x[:, None] + pos
        key = q * 0.5
        val = x[:, None] - pos
        if use_cache:
            key, val = cache.update(key, val, self.which)
        weights = torch.softmax(q @ key.transpose(-1, -2) + attention_mask, dim=-1)
        return x + (weights @ val)[:, 0]


def test_causal_branches_do_not_see_each_other():
    gen = torch.Generator().manual_seed(150)
    frozen = torch.randn(1, 17, 8, dtype=torch.float64, generator=gen)
    x = torch.randn(13, 9, 8, dtype=torch.float64, generator=gen)
    shared = frozen.clone()
    tail = x.clone()
    direct = torch.cat((frozen.expand(len(x), -1, -1), x), 1)
    for i, window in enumerate((6, None, 11, None)):
        layer = Layer(i, window)
        direct = p.stream.block(Weights, layer, direct)
        shared = p.advance(Weights, layer, i, shared, tail, lambda: None, group=5)
        torch.testing.assert_close(direct[:, :17], shared.expand(len(x), -1, -1))
        torch.testing.assert_close(direct[:, 17:], tail)
    mixed = torch.randn_like(x)
    mixed[3] = x[3]
    other = frozen.clone()
    for i, window in enumerate((6, None, 11, None)):
        other = p.advance(Weights, Layer(i, window), i, other, mixed, lambda: None, group=3)
    torch.testing.assert_close(other, shared)
    torch.testing.assert_close(mixed[3], tail[3])


def test_fanout_rejects_reuse():
    src = torch.ones((1, 3, 5, 2))
    a = p.Append(1, (src, src))
    dst = torch.zeros((4, 3, 2, 2))
    one, two = a.update(dst, dst, 1)
    assert one.shape == (4, 3, 7, 2) and torch.equal(one, two)
    assert torch.equal(one[:, :, :5], src.expand(4, -1, -1, -1))
    assert not one[:, :, 5:].any()
    with pytest.raises(ValueError):
        a.update(dst, dst, 1)
    with pytest.raises(ValueError):
        p.Append(2, (src, src)).update(dst, dst, 1)
    with pytest.raises(ValueError):
        p.Append(1, (dst, dst)).update(dst, dst, 1)


def test_contract():
    cfg = p.settings()
    assert cfg["prefix"]["group"] == 96
    for n, _, total, _ in p.task.SHAPE.values():
        assert n > 0 and total * 9 * p.DEPTH * 2 < p.LIMIT
    if not p.TOKENS.exists():
        pytest.skip("Awaiting the checked token dictionaries")
    doc = p.json.loads(p.TOKENS.read_bytes())
    assert 0 <= doc["shared_descriptions"] <= doc["test"]["distinct"]
    assert 0 <= doc["known_entries"] <= doc["test"]["chains"]
    for part in ("train", "test"):
        item = doc[part]
        assert item["source"] == p.source() and item["protocol"] == p.task.RULES
        assert item["tokens"] == p.HEADER + p.TAIL * item["distinct"]
        assert item["independent_tokens"] == (p.HEADER + p.TAIL) * item["distinct"]
