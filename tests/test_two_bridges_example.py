"""Recreate benchmark options from local path data. Reject malformed or duplicated answers."""

import gzip
import json
from itertools import combinations

import pytest

from examples.benchmark import two_bridges as g


def wheel():
    paths = [0, 1, 2, 3, 4, 5, 0, 1]
    f = dict(
        chains=[[-1 if i < 20 else 1, [1, 2], i, 33, -2, i] for i in range(97)],
        angles_mdeg={k + sign: 25.0 for k in g.AXES for sign in "+-"},
    )
    keys = [0, 1, 2, 3, 4, 5, 20, 21]
    terms = {(j,): [0, 0, 0, 0] for j in keys}
    terms.update({pair: [0, 0, 0, 0] for pair in combinations(keys, 2)})
    terms[0, 20] = [0, 0, -4_000_000, 0]
    terms[20, 21] = [0, 0, 0, 200_000_000]
    return g.wheel(f, terms, paths)


def demo():
    fixture = wheel()
    rows = [
        dict(
            level=24,
            index=i,
            carbon="private",
            wheel=fixture,
            design={"league": 0},
            challenge={"league": 1},
        )
        for i in (7, 4, 2, 3)
    ]
    y = [
        ([x * g.TICKS for x in [1, 0, -2, 2]], True),
        ([0, -1, 0, 0], True),
        ([2, 1, 2, 2], True),
        ([-10 * g.TICKS] * 4, False),
    ]
    return rows, y


def test_terms():
    v = wheel()
    assert v["pair"] == [x * g.TICKS for x in [5, 5, 4, -35]]
    assert v["single"] == [5 * g.TICKS] * 4
    assert [row[0] for row in v["rows"]] == [-2] * 6 + [2, 2]


def test_questions(monkeypatch, tmp_path):
    rows, y = demo()

    def unavailable(*args):
        raise AssertionError("No response lookup during export")

    monkeypatch.setattr(g, "inputs", lambda: rows)
    monkeypatch.setattr(g, "truth", unavailable)
    for track, n in [("design", 1), ("challenge", 4)]:
        directory = tmp_path / track
        g.main(["export", track, str(directory)])
        body = (directory / "questions.jsonl").read_bytes()
        items = [json.loads(line) for line in body.splitlines()]
        assert len(items) == n
        assert all(set(v) == {"id", "prompt"} and "121998.151" in v["prompt"] for v in items)
        assert not any(word in body for word in (b"league", b"private", b"carbon_sha256"))
        with pytest.raises(SystemExit):
            g.main(["export", track, str(directory)])
        with pytest.raises(ValueError):
            g.question(track, rows, n)
    with pytest.raises(ValueError):
        g.score("design", b"", rows, y[:-1])


def test_replay():
    rows, y = demo()
    d = g.replay("design", rows, "league")
    assert json.loads(d)["move"] == 2
    score = g.score("design", d, rows, y)
    assert score["total"]["optimal"] == score["total"]["in_band"] == 1
    assert score["total"]["mean_mdeg"] == 1e-8
    assert score["total"]["regret_mdeg"] == 0
    w = g.replay("challenge", rows, "league")
    results = g.score("challenge", w, rows, y)
    assert results["total"]["hit"] == 3
    assert results["total"]["hit_resolved"] == 2
    assert results["total"]["missed_failure"] == 1


@pytest.mark.parametrize("bad", [None, -1, 4, False, True, 2.0, "A", 0.123, [1], {}])
def test_no_silent_invalid(bad):
    rows, y = demo()
    raw = g.transfer.lines([dict(id="bridges-design-0000", move=bad)])
    result = g.score("design", raw, rows, y)
    assert result["issues"] == {"invalid": 1}
    assert result["total"]["invalid"] == 1
    assert result["total"]["optimal"] == 0
    assert result["total"]["mean_mdeg"] == -10


def test_challenge_invalid():
    rows, y = demo()
    raw = g.replay("challenge", rows, "league")
    a = g.score("challenge", raw + raw, rows, y)
    assert a["issues"] == {"duplicates": 4}
    assert a["total"]["hit"] == 0 and a["total"]["extra_mdeg"] == 20
    assert a["total"]["missed_failure"] == 3
    with pytest.raises(ValueError):
        g.score("challenge", b"x" * (g.files.MAX_BYTES + 1), rows, y)


def test_read(tmp_path, monkeypatch):
    name = "out.json.gz"
    buf = gzip.compress(b'{"value":42}')
    (tmp_path / name).write_bytes(buf)
    monkeypatch.setattr(g, "PINS", {name: g.files.digest(buf)})
    monkeypatch.setattr(g, "ROOT", tmp_path)
    assert g.read(name) == {"value": 42}
    with pytest.raises(ValueError):
        g.read("other")
    (tmp_path / name).write_bytes(b"oops")
    with pytest.raises(ValueError):
        g.read(name)


@pytest.mark.skipif("bridge-choices.json" not in g.PINS, reason="Await nominations")
def test_public():
    rows = g.inputs()
    assert len(rows) == 3072 and len(g.items("design", rows)) == 768
    for key in g.TRACKS:
        assert len(g.export(key, rows)["questions.jsonl"].splitlines()) == 3072 // g.TRACKS[key]


@pytest.mark.skipif("bridge-screen.json" not in g.PINS, reason="Await response measurements")
def test_real():
    rows = g.inputs()
    assert g.verify(rows, *g.truth(rows))["checked"] == 99
