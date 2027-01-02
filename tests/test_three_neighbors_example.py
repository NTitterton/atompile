"""Standard-library packets contain historical context without launch answers."""

import json
import runpy
from pathlib import Path

import pytest

from atompile import tooth_forecasts as f

ROOT = Path(__file__).resolve().parents[1]


def script():
    return runpy.run_path(str(ROOT / "examples/benchmark/three_neighbors.py"))


def test_earlier_only():
    tool = script()
    rows = tool["practice"]("examples")
    assert len(rows) == 96
    assert all("rule" not in r and "answer" not in r and len(r["cuts"]) == 16 for r in rows)
    assert all("rule" in r for r in tool["practice"]("rule"))
    for r in rows:
        assert r["wheel"][8] == "X" and r["wheel"][10] == "Y"
        assert len(set(r["cuts"])) == 16 and all(k[1] == r["wheel"][9] for k in r["cuts"])
        assert r["earlier"]["201"] == int(r["brake"] != 929.625)


def test_offline_files(tmp_path, capsys):
    api = script()
    dest = tmp_path / "packet"
    api["main"](["export", str(dest)])
    assert {a.name for a in dest.iterdir()} == {
        "answers.jsonl",
        "questions.jsonl",
        "instructions.txt",
    }
    blank = dest / "answers.jsonl"
    with pytest.raises(SystemExit):
        api["main"](["check", str(blank)])
    with pytest.raises(SystemExit):
        api["main"](["export", str(dest)])
    assert b"?" * 16 in blank.read_bytes()
    fill = tmp_path / "predict.jsonl"
    fill.write_bytes(f.encode("01" * 768))
    capsys.readouterr()
    api["main"](["check", str(fill)])
    assert json.loads(capsys.readouterr().out)["valid"]


def test_offline_verified():
    api = script()
    assert api["verify"]()["verified"]


def test_score_submission_and_replay(tmp_path, capsys):
    tool = script()["main"]
    predictions = tmp_path / "all_pass.jsonl"
    predictions.write_bytes(f.encode("1" * 1536))
    for mode in f.MODES:
        tool(["score", str(predictions), "--mode", mode])
        graded = json.loads(capsys.readouterr().out)
        assert graded["held"]["correct"] == 656
        assert graded["all"]["correct"] == 848
        assert graded["mode"] == mode
        tool(["replay", "always-pass", "--mode", mode])
        assert graded == json.loads(capsys.readouterr().out)
        tool(["replay", "neighbor", "--mode", mode])
        oracle = json.loads(capsys.readouterr().out)
        assert oracle["held"]["correct"] == 1152
        assert oracle["shown"]["correct"] == 384
        assert oracle["step_disagreements"] == 0
