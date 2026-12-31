"""External submissions need only the prompts, six letter scores and the offline grader."""

from __future__ import annotations

import io
import json
import sys

import pytest

from examples.benchmark import six_orders as play


def test_export_then_merge(tmp_path, monkeypatch):
    questions = tmp_path / "practice.jsonl"
    scores = tmp_path / "external.jsonl"
    answers = tmp_path / "original.jsonl"
    monkeypatch.setattr(sys, "argv", ["six_orders.py", "export", str(questions)])
    play.main()
    data = [json.loads(s) for s in questions.read_bytes().splitlines()]
    assert len(data) == 2304 and len({r["id"] for r in data}) == 2304
    assert all(set(r) == {"id", "prompt"} for r in data)
    with pytest.raises(FileExistsError):
        play.main()
    with scores.open("w") as f:
        for row in reversed(data):
            k = int(row["id"].split(".")[-1])
            # A dominant presentation bias plus a preference for original option E.
            z = [j * 8 + int((j + k) % 6 == 4) for j in range(6)]
            print(json.dumps(dict(id=row["id"], logits=z)), file=f)
    monkeypatch.setattr(sys, "argv", ["six_orders.py", "pool", str(scores), str(answers)])
    play.main()
    lines = answers.read_bytes().splitlines()
    items = play.m.s.load(play.m.before.KEY)
    decisions, errors = play.m.s.submission(lines, items, "original")
    assert not errors and len(decisions) == 384
    assert {v[0] for v in decisions.values()} == {4}
    assert sum("probability" in json.loads(x) for x in lines) == 96
    assert play.m.s.score(items, decisions)["forecast"]["balanced_accuracy"] == 0.5


@pytest.mark.parametrize(
    "z", ([True, 1, 2, 3, 4, 5], [0] * 5, [0] * 7, [1e60] * 6, ["2"] * 6, [float("nan")] * 6)
)
def test_bad_number(z):
    with pytest.raises(ValueError):
        play.scores(json.dumps(dict(id="a", logits=z)).encode())


def test_read():
    q = play.m.questions()
    good = b'{"id":"output.000.0","logits":[1,2,3,4,5,6]}\n'
    assert play.scores(good)[1] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    for blob in (
        good,
        good * 2,
        good.replace(b"output", b"bad"),
        good.replace(b'"id"', b'"id":1,"id"'),
        b"x" * 5000,
        b"{}",
    ):
        with pytest.raises(ValueError):
            play.combine(q, io.BytesIO(blob))
