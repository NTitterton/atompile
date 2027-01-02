"""Preserve half units across both views of the same two-cut game."""

import json
from dataclasses import replace

import numpy as np
import pytest

from atompile import reward_pairs as m

q = "21X1011122020Y31"


def simple(value):
    return m.scores.Result((1,) * 5, np.array([[1_000_000, value, value]], np.int64), "b" * 64)


def row():
    words = m.d.choices(q)
    first = {w: simple(i + 1) for i, w in enumerate(words)}
    pair = {
        w: {"5fs": simple(i).pack(), "1.25fs": simple(i + 1).pack()} for i, w in enumerate(words)
    }
    return m.payoff(0, q, first, pair)


def test_half_score():
    game = m.game(row())
    assert game.id == "reward-train-0000" and m.UNIT == 256_000_000
    assert game.fine[0][0] == 1 and game.coarse[0][0] == 2
    for i, c in enumerate(m.d.ACTIONS):
        for opening in range(16):
            outcome = game.play(c, opening)
            assert outcome["word"] == m.d.complete(q, c)
            for k in m.BASES:
                entry = outcome[k]
                assert entry["credit"] == 2 * i + (2 if k == "coarse" else 1)
                assert entry["score"] == entry["credit"] / 256_000_000
                assert entry["rank"] == 16 - i and entry["robust"] == 1
                assert entry["regret"] == ((15 - i) / 8_000_000 if opening == 0 else 0)
                assert entry["payoff"] == (entry["credit"] / 16_000_000 if opening == 0 else 0)


def test_invalid_game():
    game = m.game(row())
    for change in [
        dict(coarse=game.fine),
        dict(fine=game.fine[:-1]),
        dict(coarse_passed=(0,) * 16),
        dict(fine_passed=(True,) * 16),
    ]:
        with pytest.raises(ValueError):
            replace(game, **change)
    for code, key in [("4", 1), ("11", -1), ("21", True), (0, 0), ("33", 16)]:
        with pytest.raises(ValueError):
            game.play(code, key)


def test_question_has_no_dependency_on_ground_truth(monkeypatch):
    forms = json.loads(m.r.QUESTIONS.read_text())["drawings"]
    encoding = m.p.settings()["encoding"]

    def fetch(db, table, split):
        assert table == "questions" and split == "test"
        return [m.question(split, i, form, encoding) for i, form in enumerate(forms)]

    monkeypatch.setattr(m.joined, "rows", fetch)
    rows = list(m.questions(None))
    assert len(rows) == 480 and len({z["id"] for z in rows}) == len(rows)
    assert set(rows[0]) == {"id", "x", "y", "drawing", "designer", "prompt", "markers"}
    assert rows[0]["drawing"] == forms[0] and "1.25 fs" in rows[0]["designer"]
    for name, i in [("test", 480), ("train", 240), ("train", -1), ("test", True), ("other", 0)]:
        with pytest.raises(ValueError):
            m.ident(name, i)


@pytest.mark.parametrize("n", [479, 0, -1, 3841, 480.0, True])
def test_invalid_counts(n):
    with pytest.raises(ValueError):
        m.sizes(n)


def test_full_table_sizes():
    assert m.sizes(480)["trials"] == dict(train=7682, test=962)
    assert m.sizes(3840)["trials"] == dict(train=7682, test=7682)
    assert m.sizes(1127)["readouts"] == {"test": 9120}
    assert m.sizes(883)["games"] == {"train": 240}


def test_exact_readouts(monkeypatch):
    ids = m.ballot.PLAYERS
    rng = np.random.default_rng(100)
    values = {k: rng.normal(0, 7, (480, 32)).astype(np.float32) for k in ids}
    rows = list(m.readout("test", values))
    monkeypatch.setattr(m.joined, "rows", lambda *_: iter(rows))
    seen = m.recover_readout(None, "test")
    assert set(seen) == set(values)
    for k in ids:
        assert np.array_equal(values[k], seen[k])
    rows[0]["logits"][0] = 0.1
    with pytest.raises(ValueError):
        m.recover_readout(None, "test")
    with pytest.raises(ValueError):
        m.recover_readout(None, "train")
