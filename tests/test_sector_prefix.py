"""CPU validation of the Sectors observation path without a model download."""

import pytest

from nanollm.workshop import sector_prefix as s


class Codec:
    pad = 9

    def single(self, w):
        return ord(w)

    def prompt(self, text):
        return self.encode(self.render(text))

    def render(self, text):
        return "Q" + text + " "

    def encode(self, text):
        return list(map(ord, text))


def test_boundary():
    q = s.tokenize(["ABC", "G"], Codec())
    assert q.ids.shape == (2, 384)
    assert q.lengths.tolist() == [5, 3]
    assert q.ids[1, 3:].eq(9).all()
    assert q.description["tokens"] == 8
    assert q.description["bytes"] == 2 * 384 * 2880 * 2
    for prompts in (["1", "1"], [], ["1" * 390]):
        with pytest.raises(ValueError):
            s.tokenize(prompts, Codec())
    codec = Codec()
    codec.single = lambda _: 5
    with pytest.raises(ValueError, match="vocabulary"):
        s.tokenize(["5"], codec)
    codec.single = lambda q: ord(q) + 1
    with pytest.raises(ValueError, match="continuation"):
        s.tokenize(["5"], codec)


def test_only_train(tmp_path):
    obs = s.training()
    assert len(obs) == 996 and len(set(map(s.game.prompt, obs))) == 996
    assert all(set(x) == {"mass_Da", "score_milli", "options"} for x in obs)
    assert obs[0]["mass_Da"] == 120883
    with pytest.raises(ValueError, match="observations"):
        s.prepare(obs, tmp_path, "ordered")
    with pytest.raises(ValueError, match="training"):
        s.read(tmp_path, {"mode": "ordered"})
