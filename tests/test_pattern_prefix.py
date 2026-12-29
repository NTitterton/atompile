"""A model sees all query markers but no preceding target digits."""

import pytest
import torch

from nanollm.workshop import pattern_prefix as p


class Codec:
    pad = 23

    def render(self, s):
        return "[" + s + "]"

    def encode(self, s):
        return list(map(ord, s))

    def single(self, s):
        return ord(s)


def test_fixed_vocabulary():
    assert p.settings()["batch"] == 16
    assert p.source().keys() >= {"nanollm.workshop.pattern_prefix", "atompile.whole_pattern"}
    codec = Codec()
    prompts = ["few", "a very long string"]
    full = p.tokenize(prompts, codec, exhaustive=True)
    short = p.tokenize(prompts, codec)
    assert torch.equal(full.ids, short.ids)
    assert torch.equal(full.lengths, short.lengths)
    assert full.description == short.description
    assert full.lengths.shape == (2, 17)
    for i, q in enumerate(prompts):
        text = codec.render(q)
        for j, marker in enumerate(p.game.MARKERS):
            text += marker
            k = int(full.lengths[i, j])
            assert len(text) == k + 1
            assert full.ids[i, : k + 1].tolist() == codec.encode(text)
        assert full.ids[i, len(text) :].eq(codec.pad).all()


@pytest.mark.parametrize("prompts", [[], ["abc", "abc"], ["X" * 384]])
def test_input(prompts):
    with pytest.raises(ValueError):
        p.tokenize(prompts, Codec())


def test_boundaries(tmp_path):
    codec = Codec()
    codec.single = lambda _: 4
    with pytest.raises(ValueError, match="vocabulary"):
        p.tokenize(["x"], codec)
    codec = Codec()
    codec.encode = lambda s: (
        [ord(q) for q in s] + [1] * int(s.endswith(" T=7") and s.startswith("["))
    )
    with pytest.raises(ValueError, match="boundary"):
        p.tokenize(["x"], codec, exhaustive=True)
    with pytest.raises(ValueError, match="training"):
        p.read(tmp_path, {"mode": "test"})
    with pytest.raises(ValueError, match="request set"):
        p.prepare("wrong", tmp_path)
