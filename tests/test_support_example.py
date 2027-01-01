"""Independent standard-library scorer on a four-layout support exercise."""

import json

import pytest

from examples.benchmark import restore_support as b


def panel():
    features = dict(
        cuts=[[n, 30, 150, 20, 955] for n in (3, 5, 8, 8, 8)],
        fills=[[8, k, 100, -30, 22] for k in (10, 20, 30, 40)],
        twists_udeg=[35001] * 8,
    )
    return [
        dict(
            id=f"test-{i // 2:03d}-{i % 2}",
            inputs=features,
            removed=[0, 1, 2, i + 3, 15],
            menu=[7, 21, 26, 2],
        )
        for i in range(4)
    ]


def truth():
    return [
        [[(-abs(i - j) - abs(j - k)) * b.TICKS for k in range(4)] for j in range(4)]
        for i in range(4)
    ]


def test_private(monkeypatch, tmp_path):
    def read(name):
        assert name == "support-questions"
        return dict(
            protocol=b.RULE,
            version="support-questions-1",
            axes=["04", "15", "26", "37"],
            panels=dict(test=panel()),
        )

    monkeypatch.setattr(b, "read", read)
    for track in b.TRACKS:
        rows = b.inputs()
        assert rows == panel()
        subset = b.export(track, rows)
        assert set(subset) == {"questions.jsonl"}
        examples = [json.loads(z) for z in subset["questions.jsonl"].splitlines()]
        assert len(set(v["id"] for v in examples)) == len(examples) == 16
        assert all(set(v) == {"id", "prompt"} for v in examples)
        for j, v in enumerate(examples):
            assert f"A 8 {(j % 4 + 1) * 10} 100 -30 22" in v["prompt"]
            assert all(
                k not in v["prompt"] for k in ["test-", "menu", "targets", "margins", "league"]
            )
        path = tmp_path / track
        b.main(["export", track, str(path)])
        with pytest.raises(SystemExit):
            b.main(["export", track, str(path)])
        assert (path / "questions.jsonl").read_bytes() == subset["questions.jsonl"]


def test_scores():
    rows = panel()
    y = truth()
    lines = b.replay("repair", rows, rows[0]["menu"])
    score = b.score("repair", lines, rows, y)
    assert score["optimal"] == 4
    # The best repair in every menu still misses at least one diameter.
    assert score["in_band"] == 0
    assert score["regret_mdeg"] == 0
    assert score["mean_mdeg"] == -2.5
    assert score["pair_changes"] == score["both_optimal"] == 2
    assert score["swap_delta_mdeg"] == 1.0
    assert score["invalid"] == 0 and not score["issues"]
    axes = b.replay("challenge", rows, [[3, 3, 0, 0]] * 4)
    outcome = b.score("challenge", axes, rows, y)
    assert outcome["hit"] == 16
    assert outcome["extra_mdeg"] == 0
    assert outcome["missed_failure"] == 0


def test_soft_probabilities():
    rows = panel()
    for track, answers in (("repair", rows[0]["menu"]), ("challenge", [[3, 3, 0, 0]] * 4)):
        key = b.TRACKS[track]
        raw = b.replay(track, rows, answers)
        records = [json.loads(z) for z in raw.splitlines()]
        for record in records:
            x = record[key]
            record[key] = b.vote(x) if track == "repair" else [b.vote(a) for a in x]
        answers = b.transfer.lines(reversed(records))
        assert b.score(track, raw, rows, truth()) == b.score(track, answers, rows, truth())
    u = [[0.25] * 4 for _ in range(16)]
    assert b.reduce_views("repair", rows, u) == [3] * 4
    assert b.reduce_views("challenge", rows, [u[:4]] * 16) == [[0] * 4] * 4


@pytest.mark.parametrize(
    "v",
    [
        None,
        0,
        True,
        "",
        "A ",
        "E",
        "AB",
        [-1, 1, 1, 0],
        [0, 0, 0, 0],
        [True, 0, 0, 0],
        [1, 0, 0, float("nan")],
        [10**3000, 0, 0, 0],
    ],
)
def test_repair_errors(v):
    assert not b.valid("repair", v)


@pytest.mark.parametrize(
    "v",
    [
        "A",
        [True, 1, 1, 1],
        [[1, 0, 0, 0], 0, 0, 0],
        [4, 0, 0, 0],
        [1.0, 0, 1, 0],
        [-1, 0, 0, 0],
        [1, 1],
    ],
)
def test_direction_errors(v):
    assert not b.valid("challenge", v)


def test_failed_views():
    rows = panel()
    y = truth()
    lines = b.replay("repair", rows, rows[0]["menu"]).splitlines()
    partial = b"\n".join([lines[0], *lines[:-1], b"{", b'{"id":"bad"}', b'{"id":"x","id":"y"}'])
    result = b.score("repair", partial, rows, y)
    assert result["invalid"] == 2 and result["optimal"] == 2
    assert result["mean_mdeg"] == -6.0
    assert result["regret_mdeg"] == 3.5
    assert result["issues"] == dict(missing=1, duplicates=1, unreadable=2, unknown=1)
    missing = b.score("challenge", b"", rows, y)
    assert missing["invalid"] == 4
    assert missing["extra_mdeg"] == 20 and missing["hit"] == 0
    assert missing["missed_failure"] == 16
    with pytest.raises(ValueError):
        b.decoded("repair", b"\n" * 4097, len(rows))
    with pytest.raises(ValueError):
        b.decoded("repair", b" " * (b.files.MAX_BYTES + 1), len(rows))


@pytest.mark.skipif("support-questions" not in b.PINS, reason="Await support packet")
def test_public_questions():
    cases = b.inputs()
    for track in b.TRACKS:
        raw = b.export(track, cases)["questions.jsonl"]
        assert len(raw.splitlines()) == len(cases) * 4


@pytest.mark.skipif("paired-supports" not in b.PINS, reason="Await locked scores")
def test_actual():
    rows = b.inputs()
    report = b.read("paired-supports")
    tables = b.tables(rows)
    assert b.verify(rows, b.truth(rows, report), tables, report)["checked"] == 31
