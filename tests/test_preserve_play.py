"""Exercise the follow-up panel with the 1.0 standard library scoring code."""

import gzip
import json

import pytest

from examples.benchmark import preserve_play as play

f, launch = play.files, play.launch


def test_questions_need_no_solutions(tmp_path, monkeypatch):
    monkeypatch.setattr(play, "HERE", tmp_path)
    monkeypatch.setattr(play, "PINS", play.PINS.copy())

    def emit(name, data):
        raw = f.encode(data)
        play.PINS[name] = f.digest(raw)
        (tmp_path / f"protected-{name}.json").write_bytes(raw)

    words = [format(n, "016b") for n in range(2048)]
    emit("drawings", dict(drafts=words, rules=play.RULE))
    sequence = [[word, [f"{i:032x}", "0" * 32, "f" * 64]] for i, word in enumerate(words)]
    raw = f.encode([sequence[i : i + 16] for i in range(0, len(sequence), 16)])
    compressed = gzip.compress(raw)
    (tmp_path / "protected-initial.json.gz").write_bytes(compressed)
    prompts = [launch.instruction(w, i, training=True) for i, w in enumerate(words)]
    emit(
        "initial",
        dict(
            rules=play.RULE,
            plan=play.PINS["drawings"],
            drawings=2048,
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
    assert len(rows) == 2048 and all(set(q) == {"id", "prompt"} for q in rows)
    assert rows[0] == dict(id="preserve.0000", prompt=play.prompt(words[0], 0))
    assert rows[-1] == dict(id="preserve.2047", prompt=play.prompt(words[-1], 2047))
    with pytest.raises(SystemExit):
        play.main(["export", str(packet)])
    with pytest.raises(SystemExit):
        play.main(["show", "-1"])
    (tmp_path / "protected-initial.json.gz").write_bytes(compressed[:-1])
    with pytest.raises(ValueError, match="source revision"):
        play.observations()


def test_protect_the_exact_start():
    # Exchanging one old pass for two new passes raises the total and still fails.
    assert play.compare(3, 14) == dict(wins=0, recovered=2, broken=1, protected=0, net=1)
    assert play.compare(3, 3)["wins"] == 0
    assert play.compare(3, 7)["protected"] == 1
    assert play.compare(0, (1 << 127) | 1)["protected"] == 2
    for mask in (True, -1, 1 << 128):
        with pytest.raises(ValueError):
            play.compare(3, mask)


def test_keep_all_drafts_in_denominator():
    starts = [(f"preserve.{i:04d}", "0123" * 4, 3) for i in range(6)]
    answers = [[14, 0, 7] + [3] * 45] * 6
    raw = play.transfer.lines(
        [
            dict(id=starts[i][0], move=j)
            for i, j in ((0, 0), (1, 1), (2, 2), (3, 2), (3, 2), (4, True))
        ]
    )
    result = play.score(starts, answers, raw)
    assert result["issues"] == dict(duplicates=1, invalid=1, missing=1)
    score = result["score"]
    assert score["gears"] == 6 and score["valid"] == 3 and score["invalid"] == 3
    assert score["rate"] == 1 / 6 and score["wins"] == score["protected"] == 1
    assert score["improved"] == 2 and score["improved_but_broke"] == 1
    assert score["flat"] == 0 and score["signed"] == 0
    with pytest.raises(ValueError):
        play.score(starts, answers[:-1], raw)


def test_original_reports():
    entries = play.observations()
    assert len(entries) == 2048 and sum(m.bit_count() for _, _, m in entries) == 216224
    assert [k for k, w, m in entries] == [f"preserve.{i:04d}" for i in range(2048)]
    for question, (_, word, mask) in zip(play.prepare(entries), entries, strict=True):
        lines = question["prompt"].splitlines()
        assert "Keep every pass and fix a failed start." in lines[0]
        assert "no 1 becomes a 0" in lines[-1]
        assert lines[1:-1] == launch.instruction(word, mask, training=True).splitlines()[1:-1]
        assert "maximize total" not in question["prompt"]


def test_replay_every_decision():
    original = play.observations()
    assert (
        f.digest(play.transfer.lines(play.prepare(original)))
        == "f5c7954240cdf5dd22352cfd670a074c53717761d79d308387a661ff1ab0d051"
    )
    answers = play.answer_key(original)
    detail = play.verify(original, answers)
    assert sum(len(v) for v in detail["wins"].values()) == 50
    assert detail["possible"] >= max(detail["wins"]["observed"].values())
    assert detail["protected"] >= detail["possible"]
    answers[-1] = answers[-1][1:]
    with pytest.raises(ValueError):
        play.score(original, answers, b"")
