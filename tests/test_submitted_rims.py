"""Replay external answer batches without giving the policy any trajectories."""

import json
import random
import runpy
from pathlib import Path

import numpy as np
import pytest

from atompile import submitted_rims as r


def answers(tmp_path, simultaneous):
    source = runpy.run_path(str(Path("examples/benchmark/eight_moves.py")))
    rows = source["drawings"]()
    rng = random.Random(5217)
    submissions = []
    for i in range(8):
        questions = source["advance"](rows, submissions, simultaneous)
        proposals = [{"id": q["id"], "answer": rng.choice(r.d.ACTIONS)} for q in questions]
        rng.shuffle(proposals)
        file = tmp_path / f"answers-{i}.jsonl"
        file.write_text("".join(json.dumps(v) + "\n" for v in proposals))
        submissions.append(file)
    result = source["advance"](rows, submissions, simultaneous)
    return submissions, result


@pytest.mark.parametrize("simultaneous", [True, False])
def test_full_submission(tmp_path, simultaneous):
    submissions, result = answers(tmp_path, simultaneous)
    card = r.submit(submissions, simultaneous)
    assert card["frames"][-1] == [item["final"] for item in result]
    assert list(zip(*card["actions"], strict=True)) == [tuple(item["actions"]) for item in result]
    with pytest.raises(ValueError):
        r.submit(submissions, not simultaneous)
    with pytest.raises(ValueError):
        r.submit(submissions[:-1], simultaneous)
    with pytest.raises(ValueError):
        r.submit(submissions[::-1], simultaneous)
    (tmp_path / r.CARD).write_bytes(r.d.encode(card))
    assert r.locked(tmp_path, r.d.stamp(card)) == card
    card["frames"][4][5] = r.d.REFERENCE
    (tmp_path / r.CARD).write_bytes(r.d.encode(card))
    with pytest.raises(ValueError):
        r.locked(tmp_path, r.d.stamp(card))


def test_reject_bad_lines():
    keys = [str(i) for i in range(120)]
    lines = [r.d.encode(dict(id=k, answer="10")) for k in keys]
    assert r.replies(b"\n".join(lines[::-1]), keys) == ["10"] * 120
    for bad in [
        b"{}",
        b"\xff",
        b'{"answer":"00","id":"0","id":"0"}',
        lines[4],
        b'{"id":"0","answer":11}',
        b'{"id":"0","answer":"04"}',
        b"z" * 4097,
    ]:
        with pytest.raises(ValueError):
            r.replies(b"\n".join([bad, *lines[1:]]), keys)
    with pytest.raises(ValueError):
        r.replies(b"\n".join(lines[:-1]), keys)


def test_eligibility_and_oriented_reuse():
    base = r.d.REFERENCE
    cut = "1" + "0" * 15
    rotated = cut[::-1]
    blocked = "3" * 16
    denied = {int(blocked, 4)}
    own = [cut, rotated, blocked, base] * 30
    original = {base: None, cut: None}
    plan = r.allocation(own, denied, original)
    assert plan["known"] == [base, cut] and plan["invalid"] == [blocked]
    assert plan["new"] == [rotated] and plan["queue"] == [base, rotated]
    assert plan["each_order"] == 2560 and plan["new_launches"] == 1280
    assert not r.allocation([blocked] * 120, denied, original)["queue"]
    with pytest.raises(ValueError):
        r.allocation(own, denied, {**original, blocked: None})


def sample(value):
    v = r.g.score.Result((1,) * 5, np.array([[1_000_000, value, value]], np.int64), "b" * 64)
    return {k: v for k in r.f.PANELS["fine"]}


def test_shared_replay():
    base = r.d.REFERENCE
    cut = "1" + "0" * 15
    denied = "3" * 16
    start = [base] * 120
    own = {"frames": [start, start, [base, cut, denied] * 40]}
    controls = {k: [start] for k in r.e.PLAYERS}
    reference = {base: sample(7)}
    extra = {w: {k: v.pack() for k, v in sample(u).items()} for w, u in [(base, 7), (cut, 11)]}

    def evaluate():
        return r.evaluate(own, controls, {"invalid": []}, reference, extra, set(), {int(denied, 4)})

    scores = evaluate()
    assert scores["summary"]["robust"] == 80 and scores["summary"]["invalid"] == 40
    assert scores["nomination"]["wheel"] == cut and scores["summary"]["credit"] == 1440
    match = scores["comparisons"]["league"]
    assert match["ties"] == match["wins"] == match["losses"] == 40
    assert match["starts"]["gain"] == 0 and match["starts"]["loss"] == 40
    assert match["credit"] == -240
    extra[base] = extra[cut]
    with pytest.raises(ValueError):
        evaluate()
