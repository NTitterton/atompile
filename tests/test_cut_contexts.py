"""Cut Contexts keeps two paired prompts and one physical decision space."""

from __future__ import annotations

import json

import numpy as np
import pytest

from atompile import cut_contexts as m


def test_coverage_and_identifiers():
    assert m.ident("test", 4) == "reward-test-0004"
    assert m.ident("train", 4) == "cuts-train-0004"
    assert m.sizes(480)["questions"] == dict(train=3840, test=960)
    assert m.sizes(4320)["trials"] == dict(test=8642)
    for k in [0, 479, 4321, True, 480.0]:
        with pytest.raises(ValueError):
            m.sizes(k)
    for split, i in (("train", 1920), ("test", 480), ("train", False), ("blind", 2)):
        with pytest.raises(ValueError):
            m.ident(split, i)


def records():
    drawings = json.loads(m.r.QUESTIONS.read_text())["drawings"]
    settings = json.loads(m.o.CFG.read_text())["encoding"]
    return [m.question("test", i, q, settings, v) for i, q in enumerate(drawings) for v in m.VIEWS]


def test_questions_use_only_the_public_prompt_table(monkeypatch):
    dataset = records()

    def rows(db, k, split):
        assert k == "questions" and split == "test"
        return iter(db)

    monkeypatch.setattr(m.joined, "rows", rows)
    visible = list(m.questions(dataset))
    masked = list(m.questions(dataset, view="masked"))
    assert len(visible) == len(masked) == 480
    for a, b in zip(visible, masked, strict=True):
        assert set(a) == {"id", "view", "drawing", "x", "y", "designer", "prompt", "markers"}
        assert a["drawing"] == b["drawing"] and a["prompt"] == b["prompt"]
        for j, (text, hidden) in enumerate(zip(a["markers"], b["markers"], strict=True)):
            w = m.d.complete(a["drawing"], m.d.ACTIONS[j])

            def block(idx, w=w):
                return "".join(w[(idx + d) % 16] for d in (-1, 0, 1, -2, 2))

            x, y = block(a["x"]), block(a["y"])
            assert f":{x}/{y}@" in text
            assert f":{x[:3]}99/{y[:3]}99@" in hidden
    with pytest.raises(ValueError):
        list(m.questions(dataset, view="both"))
    for seq in (
        dataset[:-1],
        dataset + dataset[:1],
        dataset[::-1],
        [dataset[0], dataset[3], *dataset[2:]],
    ):
        with pytest.raises(ValueError):
            list(m.questions(seq))
    dataset[1]["markers"][0] = dataset[0]["markers"][0]
    with pytest.raises(ValueError):
        list(m.questions(dataset))


def test_all_digit_scores_round_trip(monkeypatch):
    rng = np.random.default_rng(815)
    truth = {
        v: {k: rng.standard_normal((480, 32), dtype=np.float32) for k in m.ballot.PLAYERS}
        for v in m.VIEWS
    }
    rows = [r for v in m.VIEWS for r in m.readout(v, truth[v])]
    assert len(rows) == 9600
    monkeypatch.setattr(m.joined, "rows", lambda db, k, s: iter(db))
    scores = m.recover_readout(rows)
    for v in m.VIEWS:
        for k in m.ballot.PLAYERS:
            np.testing.assert_array_equal(scores[v][k], truth[v][k])
    for extra in (rows[:-1], rows[::-1], rows + rows[:1]):
        with pytest.raises(ValueError):
            m.recover_readout(extra)
    for x in (True, 0.1, float("nan"), 4e7):
        rows[0]["logits"][0] = x
        with pytest.raises(ValueError):
            m.recover_readout(rows)
    with pytest.raises(ValueError):
        list(m.readout("swapped", truth["masked"]))
    truth["visible"]["base"][0, 0] = np.inf
    with pytest.raises(ValueError):
        list(m.readout("visible", truth["visible"]))


def test_zero_based_ties():
    one = [m.p.SCALE // 16] * 16
    votes = {k: [one] * 480 for k in m.o.POLICIES}
    answers = {k: ["00"] * 480 for k in m.tally.METHODS}
    docs = dict(votes=dict(policies=votes), union=dict(choices=answers))
    rows = list(m.moves(docs))
    assert len(rows) == 4320
    assert sum(not row["probabilities"] for row in rows) == 1440
    answers[m.tally.PRIMARY][0] = "01"
    with pytest.raises(ValueError):
        list(m.moves(docs))
