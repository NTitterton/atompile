"""Separate observed single substitutions, pair responses and interventions."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import feedback_tables as t


def prompt(phases=2):
    return t.q.Feedback(
        "0" * 16, phases, np.full((16, 4, 8), 100 * phases * t.g.c.DENOM, dtype=np.int64)
    )


@pytest.mark.parametrize(
    ("part", "i", "phases"), [("test", 959, 2), ("test", 0, 2), ("train", 1023, 1)]
)
def test_both_questions(part, i, phases):
    p = prompt(phases)
    item = t.question(part, i, p, set())
    lines = item["informed"].splitlines()
    assert lines.pop(2) == "Incumbent worst load 0, next 1, gap 0 in squared error."
    assert item["prompt"] == "\n".join(lines)
    assert t.unpack(part, i, item, set()).pack() == p.pack()
    assert item["cost"] == [100 * p.denom] * 8
    task = t.request(part, i)
    assert tuple(item["loads"]) == task.loads
    other = copy.deepcopy(item)
    other["informed"] = item["prompt"]
    with pytest.raises(ValueError, match="prompt"):
        t.unpack(part, i, other, set())
    with pytest.raises(ValueError):
        t.request(part, t.SIZES[part])


def test_observation_does_not_read_trials():
    pa = pytest.importorskip("pyarrow")
    example = t.question("test", 3, prompt(), set())

    def batches(name, part, offset, take):
        assert (name, part, offset, take) == ("games", "test", 3, 1)
        return [pa.RecordBatch.from_pylist([example])]

    data = SimpleNamespace(batches=batches)
    assert t.observe(data, "test", 3, set()).pack() == prompt().pack()


def test_one_score_row_per_player(monkeypatch):
    m = t.m
    p = prompt()
    candidates = {
        view: {k: np.zeros((1, width), dtype="<f4") for k, width in m.columns(view).items()}
        for view in m.VIEWS
    }
    players = m.g.game.requests("train")
    ref = players, [p.draft] * len(players), np.broadcast_to(np.int64(0), (len(players), 432, 8))
    trial = m.key("informed", "plain", m.a.DESIGNERS[1])
    attack = m.key("plain", "informed", m.a.TESTERS[-1])
    candidates["plain"][trial][0, 8] = 4
    candidates["informed"][attack][0, 5] = 2
    candidates["informed"]["base"][0, 4] = 3
    picks = m.decode(candidates, [p], set(), ref, requests=t.api.REQUESTS[:1])
    monkeypatch.setattr(m, "N", 1)
    records = list(t.submissions(picks, candidates))
    assert len(records) == 50
    assert sum(len(r["logits"]) for r in records) == picks["logits"]
    for r in records:
        assert r["logits"] == candidates[r["view"]][r["player"]][0].tolist()
        if r["player"] in m.TESTERS:
            assert r["load_index"] == 5 * (r["player"] == attack)
            assert r["word"] is r["action"] is None
        else:
            assert r["load_index"] is None
            assert t.prior.submit(p, r["action"]) == r["word"]
    assert next(r["action"] for r in records if r["player"] == trial) == 8
    assert records[25]["player"] == "base" and records[25]["action"] == 4
    assert t.COUNTS["decisions"] == dict(test=48000)
    assert t.COUNTS["trials"] == dict(train=442368, test=414720)
