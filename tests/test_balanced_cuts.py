"""Keep signed challenges on complete, distinct mass-matched wheels."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import balanced_cuts as m
from atompile import cut_replay as r
from examples.benchmark import predict_signs as example


def rankings():
    return json.loads(Path("reports/all-cuts-ranks.json").read_bytes())


def test_rosters():
    assert m.WHEELS == 207
    assert m.SIZES["drawings"]["geometry"] == 453
    assert m.SIZES["rankings"]["geometry"] == 3312
    assert m.SIZES["readouts"]["test"] * 16 == m.c.TOTAL == 238336
    assert m.SIZES["loads"] == dict(nominated=88, fresh=1568)
    assert m.SIZES["decisions"] == dict(forecaster=3332, inspector=2352)
    assert len(m.PLANS) == len(set(m.PLANS.values())) == 19


@pytest.mark.parametrize("role", m.ROLES)
def test_clean_questions(role):
    board = m.p.build()
    questions = list(m.questions(role, board))
    assert len({x["id"] for x in questions}) == m.p.SIZE
    assert all(set(x) == {"id", "prompt"} for x in questions)
    assert (
        example.transfer.lines(questions)
        == example.export(role, board["training"], board["evaluation"])["questions.jsonl"]
    )
    assert all("targets" not in x for x in m.inputs(board))
    assert [x["targets"] for x in m.training(board)] == [x["targets"] for x in board["training"]]


def test_rankings_only(monkeypatch):
    plan = rankings()
    ranks = list(m.rankings(plan))

    def rows(db, table, part):
        assert (table, part) == ("rankings", "geometry")
        return iter(ranks)

    monkeypatch.setattr(m.joined, "rows", rows)
    for group, n in m.rank.COUNTS.items():
        for player in m.rank.PLAYERS:
            expected = plan["ranks"][group][player]["order"]
            assert m.recommend(None, group, player, 4) == expected[:4]
            assert m.recommend(None, group, player, n) == expected
    for args in [
        ("one", "league", 0),
        ("four", "league", True),
        ("two", "random", 1),
        ("one", "prior", 7),
    ]:
        with pytest.raises(ValueError):
            m.recommend(None, *args)
    ranks[0]["position"] = 3
    with pytest.raises(ValueError, match="ranking"):
        m.recommend(None, ranks[0]["group"], ranks[0]["player"], 1)


def test_one_inspection_cost_per_wheel(monkeypatch):
    a, b = "one-02", "one-06"

    def signed(name):
        return [
            dict(gear=name, sign=k, passed=(name == b or i >= 2)) for i, k in enumerate(m.LABELS)
        ]

    data = {"nominated": signed(a), "fresh": signed(b)}

    def rows(db, table, part):
        assert table == "loads"
        return iter(data[part])

    monkeypatch.setattr(m.joined, "rows", rows)
    assert m.play(None, "one", [b, a]) == dict(
        mass_mDa=122196375,
        budget=2,
        best=8,
        winners=[b],
        complete=1,
        trials=[dict(gear=b, passed=8, failed=[]), dict(gear=a, passed=6, failed=["04+", "04-"])],
    )
    for names in ([], [a, a], ["two-01-04"], [b, "one-99"], [True]):
        with pytest.raises(ValueError):
            m.play(None, "one", names)
    data["fresh"].pop()
    with pytest.raises(ValueError, match="eligible"):
        m.play(None, "one", [b])
    data["fresh"].append(data["fresh"][0])
    with pytest.raises(ValueError, match="Repeated"):
        m.play(None, "one", [b])


def test_recover_every_float(monkeypatch):
    rng = np.random.default_rng(452)
    raw = {
        str(i): m.c.pack(
            {k: rng.standard_normal((n, 16), dtype=np.float32) for k in m.c.order(False)}, i
        )
        for i, n in enumerate(m.c.CONTEXTS)
    }
    values = list(m.readouts(raw))
    monkeypatch.setattr(m.joined, "rows", lambda *_: iter(values))
    assert m.recover(None) == raw
    first = values[0]
    values[0], values[1] = values[1], first
    with pytest.raises(ValueError, match="reassigned"):
        m.recover(None)
    values[0], values[1] = first, values[0]
    values.append(first)
    with pytest.raises(ValueError, match="Surplus"):
        m.recover(None)
    values.pop()
    values[-1]["logits"][-1] = float("nan")
    with pytest.raises(ValueError, match="binary"):
        m.recover(None)


def test_requirements():
    with pytest.raises(ValueError, match="rules"):
        r.require({}, {})
    with pytest.raises(ValueError, match="Unknown force"):
        r.trials({}, {}, "heldout", {})
