"""Exercise the follow-up panel with the 1.0 standard library scoring code."""

import gzip
import json

import pytest

from examples.benchmark import neighbor_play as play

f, launch = play.files, play.launch


def test_questions_need_no_solutions(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "HERE", tmp_path)
    monkeypatch.setattr(play, "PINS", play.PINS.copy())

    def emit(name, data):
        raw = f.encode(data)
        play.PINS[name] = f.digest(raw)
        (tmp_path / f"neighbor-{name}.json").write_bytes(raw)

    words = [format(n, "016b") for n in range(512)]
    emit("drawings", dict(drafts=words, rules=play.RULE))
    sequence = [[word, [f"{i:032x}", "0" * 32, "f" * 64]] for i, word in enumerate(words)]
    raw = f.encode([sequence[i : i + 8] for i in range(0, len(sequence), 8)])
    compressed = gzip.compress(raw)
    (tmp_path / "neighbor-initial.json.gz").write_bytes(compressed)
    prompts = [launch.instruction(w, i, training=True) for i, w in enumerate(words)]
    emit(
        "initial",
        dict(
            rules=play.RULE,
            plan=play.PINS["drawings"],
            drawings=512,
            split="initial",
            proposals=None,
            archive=f.digest(compressed),
            payload=f.digest(raw),
            prompts={"observed": f.digest(f.encode(prompts))},
        ),
    )
    packet = tmp_path / "packet"
    play.main(["export", str(packet)])
    (questions,) = packet.iterdir()
    assert questions.name == "questions.jsonl"
    rows = [json.loads(line) for line in questions.read_bytes().splitlines()]
    assert len(rows) == 512 and all(set(q) == {"id", "prompt"} for q in rows)
    assert rows[0] == dict(id="neighbor.000", prompt=launch.instruction(words[0], 0))
    assert rows[-1] == dict(id="neighbor.511", prompt=launch.instruction(words[-1], 511))
    with pytest.raises(SystemExit):
        play.main(["export", str(packet)])
    with pytest.raises(SystemExit):
        play.main(["show", "-1"])
    (tmp_path / "neighbor-initial.json.gz").write_bytes(compressed[:-1])
    with pytest.raises(ValueError, match="source revision"):
        play.observations()


def test_denominator_and_fallback():
    word = "0123" * 4
    starts = [(f"neighbor.{i:03d}", word, 3) for i in range(5)]
    answers = [[(14, 0), (0, 0)] + [(7, 1)] * 46] * 5
    raw = play.transfer.lines(
        [dict(id=starts[i][0], move=j) for i, j in ((0, 0), (1, 1), (2, 2), (2, 2), (3, True))]
    )
    result = play.score(starts, answers, raw)
    stats = result["score"]
    assert stats["mean"] == 0.2 and stats["valid"] == 2
    assert stats["gain"] == 1 and stats["raw"] == -1
    assert stats["accepted_new"] == 2 and stats["accepted_losses"] == 1
    assert result["issues"] == dict(duplicates=1, invalid=1, missing=1)


@pytest.mark.skipif(
    not (play.HERE / "neighbor-results.json").exists(), reason="Complete all measurements first"
)
def test_all_recorded_players():
    starts = play.observations()
    matrix = play.answer_key(starts)
    assert len(starts) == len(matrix) == 512
    report = play.verify(starts, matrix)
    assert set(report) == {"observed", "swapped"}
    assert len(report["observed"]) == len(report["swapped"]) == 43
    for k in ("table", "neighbors", "best"):
        assert report["observed"][k] == report["swapped"][k]
