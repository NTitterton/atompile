"""Keep each displayed choice attached to the intended physical move."""

import json

import numpy as np
import pytest

from atompile import cut_permutations as m

q = "21X1011122020Y31"


def game():
    row = tuple(tuple(100 * x + y for y in range(16)) for x in range(16))
    return m.prior.Game(m.ident("test", 0), q, row, (128,) * 16)


def sample(view="shuffled"):
    encoding = json.loads(m.p.CFG.read_bytes())["encoding"]
    return m.question("test", view, 0, q, encoding, m.r.orders("test", view)[0])


def test_independent_offers():
    simple, listing, mirrored = (sample(v) for v in m.r.VIEWS)
    assert simple["prompt"] == listing["prompt"] == mirrored["prompt"]
    assert listing["cuts"] == mirrored["cuts"][::-1] and listing["openings"] == mirrored["openings"]
    assert (
        len(
            {
                tuple(v)
                for v in [simple["cuts"], listing["cuts"], listing["openings"], mirrored["cuts"]]
            }
        )
        == 4
    )
    entry = game()
    for c, o in zip(listing["cuts"], listing["openings"], strict=True):
        i = listing["cuts"].index(c)
        assert (
            listing["markers"][i]
            == simple["markers"][c].split("@")[0] + "@" + simple["markers"][o].split("@")[1]
        )
        for j, k in enumerate(listing["openings"]):
            result = m.play(entry, listing, i, j)
            assert result == entry.play(m.d.ACTIONS[c], k) == m.play(entry, mirrored, 15 - i, j)
            assert result["local"] == (100 * c + k) / m.p.DIVISOR


@pytest.mark.parametrize("value", [-1, 16, True, 1.1, "2", None])
def test_invalid_indices(value):
    with pytest.raises(ValueError):
        m.play(game(), sample(), value, 0)
    with pytest.raises(ValueError):
        m.play(game(), sample(), 0, value)


def test_no_pair_substitution():
    row = sample()
    with pytest.raises(ValueError):
        m.play(game(), dict(row, id=m.ident("test", 1)), 0, 0)
    with pytest.raises(ValueError):
        m.play(game(), dict(row, cuts=[0] * 16), 0, 0)
    with pytest.raises(ValueError):
        list(m.questions(None, "train", "mirrored"))
    with pytest.raises(ValueError):
        m.ident("test", 480)


def test_questions_cannot_read_measurements(monkeypatch):
    first = sample("standard")

    def isolated(db, key, part):
        assert (db, key, part) == (None, "questions", "test")
        yield first
        raise AssertionError("scanned beyond first prompt")

    monkeypatch.setattr(m.joined, "rows", isolated)
    assert next(m.questions(None, view="standard")) == first
    assert not {"choices", "answers", "robust", "logits", "truth", "outcomes"} & first.keys()
    first["openings"].reverse()
    with pytest.raises(ValueError):
        next(m.questions(None, view="standard"))


def test_counts_and_digits():
    assert m.sizes()["questions"] == {"train": 3840, "test": 1440}
    assert m.sizes()["readouts"]["test"] * 32 == m.ballot.READOUTS == 1704960
    assert m.sizes()["moves"]["test"] == 20160
    one = np.zeros((1440, 32), np.float32)
    scores = dict.fromkeys(m.ballot.PLAYERS, one)
    first = next(m.readout(scores))
    assert first == dict(id=m.ident("test", 0), view="standard", player="base", logits=[0.0] * 32)
    one[0, 0] = np.nan
    with pytest.raises(ValueError):
        next(m.readout(scores))
