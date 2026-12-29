"""Read and score raw restricted predictions with no model installation."""

import gzip
import math

import pytest

from atompile import practice_scores as a


def inputs():
    rows = a.questions()
    values = {
        k: [[float((i + j + h) % 6) for h in range(6)] for i in range(len(rows))]
        for j, k in enumerate(a.POLICIES)
    }
    return rows, dict(ids=[[q["view"], q["id"]] for q in rows], scores=values)


def test_roster_and_ties():
    assert len(set(a.POLICIES)) == 28
    assert a.POLICIES[0] == "base"
    assert a.choose([-3.0, -2.0, -1.0, 0.0, 0.0, -5.0]) == 3
    for value in (1, True, 2**-200, 0.1, -math.inf, 1e39, math.nan, None):
        with pytest.raises(ValueError):
            a.choose([value] + [0.0] * 5)
    for bad in ([], [0.0] * 7, None, "ABCDEF"):
        with pytest.raises(ValueError):
            a.choose(bad)


def test_all_presentations():
    rows, data = inputs()
    codes = a.validate_scores(data, rows)
    assert sum(map(len, codes.values())) == 18816
    assert codes["base"][:8] == [5, 4, 3, 2, 1, 0, 5, 4]
    for policy in a.POLICIES:
        for view, n in zip(a.s.ORDERS, (384, 288), strict=True):
            out = a.submission(rows, data, policy, view)
            assert len(out) == n
            played, issues = a.s.submission(out, rows[:384], view)
            assert len(played) == n and issues == {}
            for i, q in enumerate(rows):
                if q["view"] != view:
                    continue
                pick, probability = played[q["id"]]
                assert pick == (codes[policy][i] + (3 if view == "rotated" else 0)) % 6
                if q["event"] == "forecast":
                    assert probability == a.s.probability(data["scores"][policy][i])


def test_invalid_record():
    rows, data = inputs()
    with pytest.raises(ValueError):
        a.validate_scores(data, rows[::-1])
    with pytest.raises(ValueError):
        a.submission(rows[::-1], data, "base", "original")
    with pytest.raises(ValueError):
        a.submission(rows, data, "tester", "original")
    data["scores"]["base"].pop()
    with pytest.raises(ValueError):
        a.validate_scores(data, rows)
    del data["scores"]["base"]
    with pytest.raises(ValueError):
        a.validate_scores(data, rows)


def test_archive_and_replay(tmp_path):
    rows, data = inputs()
    codes = a.validate_scores(data, rows)
    raw, receipt, proof = (tmp_path / name for name in ("scores.gz", "report", "proof"))
    blob = a.encode(data)
    raw.write_bytes(gzip.compress(blob))
    fields = dict(
        history=a.sha(blob),
        decisions=a.sha(a.encode(codes)),
        prefix={"test": 1},
        count=18816,
        logits=112896,
    )
    note = dict(
        version="practice-designers-1", packet=a.s.RECEIPT, policies=28, questions=672, **fields
    )
    receipt.write_bytes(a.encode(note))
    pin = a.sha(receipt.read_bytes())
    assert a.load(pin, report=receipt, raw=raw) == (note, data)
    replay = dict(version="practice-replay-1", record=pin, **fields)
    proof.write_bytes(a.encode(replay))
    assert a.verify_replay(note, pin, a.sha(proof.read_bytes()), proof) == replay
    for new in (dict(count=18817), dict(decisions="different"), dict(record="other")):
        proof.write_bytes(a.encode({**replay, **new}))
        with pytest.raises(ValueError):
            a.verify_replay(note, pin, a.sha(proof.read_bytes()), proof)
    with pytest.raises(ValueError):
        a.verify_replay(note, pin, "stale", proof)
    receipt.write_bytes(a.encode(dict(note, logits=18816)))
    with pytest.raises(ValueError):
        a.load(a.sha(receipt.read_bytes()), report=receipt, raw=raw)
    receipt.write_bytes(a.encode(note))
    raw.write_bytes(gzip.compress(blob + b" "))
    with pytest.raises(ValueError):
        a.load(pin, report=receipt, raw=raw)
