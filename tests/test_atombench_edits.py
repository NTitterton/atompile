"""Compare the independent test adapter with the original simulation checks."""

import json
import sys
from pathlib import Path

import pytest

from atombench import cli, edits, files, runner, transfer


def call(capsys, *args):
    cli.main([*map(str, args), "--json"])
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("name", edits.NAMES)
def test_transfer_without_keys(monkeypatch, name, tmp_path):
    # Use fresh caches to catch accidental dependencies even after another test.
    files.report.cache_clear()
    edits.track.cache_clear()
    seen = set()
    saved = files.read

    def inputs(path):
        if path not in {
            files.CREDIT,
            "reports/new-wheels.json",
            "reports/new-wheels.json.gz",
            "reports/launch-repair-plan.json",
            "reports/launch-training.json",
            "reports/launch-training.json.gz",
        }:
            raise AssertionError(f"Reading grades to collect answers ({path})")
        seen.add(path)
        return saved(path)

    monkeypatch.setattr(files, "read", inputs)
    track = edits.track(name)
    packet = track.export()
    assert sorted(packet) == ["Diamond_Machine_Parts.LICENSE", "README.txt", "questions.jsonl"]
    q = [json.loads(x) for x in packet["questions.jsonl"].splitlines()]
    assert len(q) == track.game.N
    assert all(set(row) == {"id", "prompt"} for row in q)
    assert files.digest(packet["questions.jsonl"]) == track.packet
    assert (
        "reports/" + ("new-wheels.json.gz" if name == "interiors" else "launch-training.json.gz")
        in seen
    )
    actual = []

    def answer(p):
        actual.append(p)
        return {"move": 1}

    receipt = runner.collect(tmp_path / name, answer, runner.EXAMPLE, track=name)
    assert receipt["track"] == name
    assert receipt["packet"] == track.packet
    assert actual == [v["prompt"] for v in q]
    assert len(receipt["files"]) == 2


@pytest.mark.parametrize("name", edits.NAMES)
def test_all_submissions_and_totals(capsys, name, tmp_path):
    track = edits.track(name)
    stats = call(capsys, name, "verify")
    entrants = call(capsys, name, "list")
    assert stats["questions"] == track.game.N
    assert stats["options"] == track.game.N * track.game.WIDTH
    board = call(capsys, name, "board")
    assert set(board) == set(entrants["players"]) == set(track.votes())
    assert "base" in board and "best" in board
    raw = tmp_path / "base"
    scores = call(capsys, name, "replay", "base", "--save", raw)
    assert not scores["issues"]
    assert track.compact(scores) == board["base"]
    assert scores == call(capsys, name, "score", raw / "answers.jsonl", "--strict")
    assert set(call(capsys, name, "export", tmp_path / "questions")) == set(track.export())
    q = call(capsys, name, "show", entrants["first"])
    detail = call(capsys, name, "explain", q["id"])
    assert detail["prompt"] == q["prompt"]
    assert len(detail["options"]) == track.game.WIDTH
    assert detail["options"][detail["best"]]["move"] == track.votes()["best"][0]
    assert scores["packet"] == stats["questions_sha256"]
    if name == "interiors":
        assert call(capsys, name, "board", "--shared")["first"] == board["first"]
        nominal = scores["grids"]["original"]["all"]
        assert nominal["wheels"] == nominal["valid"] == 96
        assert len(scores["grids"]["shifted"]) == 4
    else:
        assert scores["test"]["valid"] == 128
        assert board["best"]["gain"] >= board["base"]["gain"]


@pytest.mark.parametrize("name", edits.NAMES)
def test_stream_protocol_and_receipt(capsys, tmp_path, name):
    track = edits.track(name)
    dst = tmp_path / name
    gen = iter(track.votes()["base"])
    settings = {**runner.EXAMPLE, "model": "replay", "decoding": "archived base"}
    runner.collect(dst, lambda p: {"move": next(gen)}, settings, track=name)
    record = call(capsys, name, "inspect", dst)
    expected, rows = track.replay("base")
    assert record["scores"] == expected
    assert rows == (dst / "answers.jsonl").read_bytes()
    assert record["attempts"] == {"original": track.game.N}
    with pytest.raises(FileExistsError):
        runner.collect(dst, lambda p: None, settings, track=name)
    with pytest.raises(ValueError):
        runner.inspect(dst, track="not-a-test")
    (dst / "answers.jsonl").write_bytes(rows[::-1])
    with pytest.raises(ValueError, match="Different"):
        runner.inspect(dst, track=name)


@pytest.mark.parametrize("name", edits.NAMES)
def test_no_dropping_hard_cases_or_credit_for_malformed_moves(name, capsys, tmp_path):
    track = edits.track(name)
    q = track.questions()
    raw = transfer.lines([{"id": q[0]["id"], "move": 0}] * 2 + [{"id": q[1]["id"], "move": True}])
    proposal = tmp_path / "incomplete"
    proposal.write_bytes(raw)
    with pytest.raises(SystemExit) as exc:
        cli.main([name, "score", str(proposal), "--json", "--strict"])
    assert exc.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["issues"] == dict(duplicates=1, invalid=1, missing=track.game.N - 2)
    assert result["track"] == name
    if name == "interiors":
        assert all(r["all"]["reward"] == -1 for r in result["grids"].values())
    else:
        assert result["test"]["mean"] == result["test"]["same"] == result["test"]["valid"] == 0


def test_unknown_tracks_and_views():
    with pytest.raises(ValueError):
        edits.track("practice")
    with pytest.raises(ValueError):
        edits.track("interiors").questions("shifted")
    with pytest.raises(ValueError):
        edits.track("interiors").question("vault.005")


def test_transferred_software_has_no_hidden_project_dependency():
    # Source and wheel files have the same paths, even in an isolated zipapp.
    builder = Path("scripts/build_atombench.py").read_text()
    for file in ("edits", "transfer", "transfer_cli", "interiors", "launch"):
        assert f'"atombench/{file}.py"' in builder
    assert sys.version_info >= (3, 11)
