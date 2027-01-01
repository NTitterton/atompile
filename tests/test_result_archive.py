"""Build a small synthetic four-wheel ballot using only the published prompts."""

from __future__ import annotations

import json

import pyarrow as pa
import pytest

from atombench import files, transfer
from nanollm.workshop import result_archive as a

r = a.api


class Tables:
    def __init__(self, columns):
        self.columns = columns

    def batches(self, config, split, *, offset=0, take=None):
        assert split == "torque_bid"
        return self.columns[config].slice(offset, take).to_batches(max_chunksize=3)


def example():
    split = "torque_bid"
    _, _, questions, _ = a.prompts.entry()["packet"]("torque-bid")
    replies = {}
    summary = {}
    for player in r.players(split):
        amount = 1000 if player == r.BASE else 0
        raw = transfer.lines(dict(id=q["id"], torque_pN_nm=amount) for q in questions)
        replies[player] = raw
        grade = dict(invalid=0, issues={}, result={"mean_pN_nm": float(amount)})
        summary[player] = dict(sha256=files.digest(raw), grade=grade)
    return split, questions, replies, summary


def test_all_answers_and_slice():
    split, q, replies, summary = example()
    tabs = a.tables(split, q, replies, summary)
    assert {k: v.num_rows for k, v in tabs.items()} == dict(answers=56, scores=14)
    db = Tables(tabs)
    assert r.scores(db, split)[r.BASE]["value"] == 1000.0
    assert r.answers(db, split, r.BASE) == replies[r.BASE]
    assert r.answers(db, split, "inkling/base") == replies["inkling/base"]
    assert len(r.replay_split(db, split)) == 14
    assert r.entries(db, split)[2]["unit"] == 2
    with pytest.raises(ValueError):
        a.tables(split, q[::-1], replies, summary)
    with pytest.raises(ValueError):
        a.tables(split, q, replies | {r.BASE: replies[r.BASE].rstrip()}, summary)
    with pytest.raises(ValueError):
        a.tables(split, q, replies, {})
    with pytest.raises(ValueError):
        a.tables(split, q, replies, summary, [])


@pytest.mark.parametrize(
    ("col", "value"),
    [
        ("position", 3),
        ("id", "mismatch"),
        ("event", "no"),
        ("prompt_sha256", "f" * 64),
        ("reply", "{}"),
        ("seed", 1234),
        ("before", "a" * 32),
        ("win", True),
    ],
)
def test_changed_answer(col, value):
    split, q, replies, summary = example()
    tabs = a.tables(split, q, replies, summary)
    rows = tabs["answers"].to_pylist()
    rows[0][col] = value
    tabs["answers"] = pa.Table.from_pylist(rows, schema=a.SCHEMAS["answers"])
    with pytest.raises(ValueError):
        r.replay_split(Tables(tabs), split)


def test_reject_wrong_vote_even_with_its_own_grade():
    split, q, replies, summary = example()
    replies[r.LEAGUE] = replies[r.BASE]
    summary[r.LEAGUE] = summary[r.BASE]
    db = Tables(a.tables(split, q, replies, summary))
    with pytest.raises(ValueError, match="three-seed vote"):
        r.replay_split(db, split)


def test_signed_launch_masks():
    panel = (2**127, [0 if i % 2 else 2**127 for i in range(48)])
    assert a.selected("inspect_test", {"checks": [127] * 48}, panel) == dict(
        before="8" + "0" * 31, caught_mask="a" * 12
    )
    assert a.selected("preserve", {"move": 47}, panel) == dict(
        before="8" + "0" * 31, after="0" * 32
    )
    with pytest.raises(ValueError):
        a.selected("torque_bid", {}, panel)
    with pytest.raises(ValueError):
        a.selected("inspect_test", {}, None)


def test_exported_receipts():
    if not a.PROOF.is_file():
        return
    receipt = json.loads(a.RECEIPT.read_bytes())
    proof = json.loads(a.PROOF.read_bytes())
    assert proof["dataset"] == receipt["sha256"]
    assert proof["primary"] == json.loads(a.grades.SCORE.read_bytes())["primary"]
    assert proof["packets"] == 126 and proof["replies"] == 126336 and proof["ensembles"] == 27072
    assert receipt["counts"] == proof["counts"] == r.COUNTS
    for k, v in a.details().items():
        assert receipt[k] == proof[k] == v
