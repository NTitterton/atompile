"""Protect the small training-only example and compare it to the independent grader."""

import csv
import hashlib
import json
import os
from pathlib import Path

import pytest

from atombench import edits, launch
from examples.benchmark import learn_launch as demo


def run_rows(i, word, changes):
    yield {"id": i, "action": -1, "word": word, "passed": "f"}
    for j in range(48):
        yield {"id": i, "action": j, "passed": changes.get(j, "f")}


def test_mean_after_fallback_and_order():
    first = list(run_rows(0, "2" * 16, {1: "3f", 2: "ff"}))
    second = list(run_rows(1, "2" * 16, {1: "3f", 2: "0"}))
    totals, counts = demo.fit(first + second)
    assert demo.edits("2" * 16)[:3] == [(0, "2", "0"), (0, "2", "1"), (0, "2", "3")]
    assert totals[0, "2", "3"] == 4 and counts[0, "2", "3"] == 2
    assert totals[0, "2", "1"] == 4
    for mask in (0, 1, (1 << 128) - 1):
        assert demo.choose(launch.instruction("2" * 16, mask), totals, counts) == 1
    with pytest.raises(ValueError):
        demo.choose("Wrong problem", totals, counts)
    for bad in (first[1:], first[:-1], first + first[-1:], first[:2] + first[3:] + first[2:3]):
        with pytest.raises(ValueError):
            demo.fit(bad)


def test_only_matching_release(tmp_path):
    data = tmp_path / "questions.jsonl"
    data.write_bytes(edits.track("launch").export()["questions.jsonl"])
    assert hashlib.sha256(data.read_bytes()).hexdigest() == demo.PROMPTS == launch.PACKET
    with pytest.raises(ValueError, match="Expected"):
        demo.learn(data, data, tmp_path / "answers")
    assert not (tmp_path / "answers").exists()
    data.write_bytes(data.read_bytes().replace(b"launch.002", b"launch.000"))
    with pytest.raises(ValueError, match="Expected"):
        demo.checked(data, demo.PROMPTS)


def test_fit_real_trials(tmp_path):
    folders = [Path("artifacts/tables"), Path("artifacts/experiments")]
    if extra := os.environ.get("ATOMPILE_EXPERIMENTS_EXTRA"):
        folders.append(Path(extra))
    trials = next(
        (
            p
            for root in folders
            if (p := root / "start-repairs/data/trials/train/trials-train.parquet").is_file()
        ),
        None,
    )
    if trials is None:
        pytest.skip("Needs the Start Repairs trials/train selection")
    track = edits.track("launch")
    packet = tmp_path / "questions.jsonl"
    packet.write_bytes(track.export()["questions.jsonl"])
    out = tmp_path / "learned"
    demo.learn(trials, packet, out)
    expected, submitted = track.replay("table")
    answers = (out / "answers.jsonl").read_bytes()
    assert answers == submitted
    assert track.score(answers) == expected
    assert json.loads(answers.splitlines()[0]) == {"id": "launch.000", "move": 16}
    stats = expected["test"]
    assert (stats["valid"], stats["gain"], stats["accepted_losses"]) == (128, 425, 255)
    with (out / "table.csv").open(encoding="utf-8", newline="") as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == 192 and sum(int(x["trials"]) for x in table) == 512 * 48
    assert [(r["gains"], r["trials"]) for r in table if (r["tooth"], r["old"]) == ("5", "2")] == [
        ("270", "116"),
        ("340", "116"),
        ("260", "116"),
    ]
    with pytest.raises(FileExistsError):
        demo.learn(trials, packet, out)
