"""The installed and single-file programs use the original prompt and grading files."""

import importlib
import json
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

from atombench import __version__, cli, files, practice


def command(capsys, *args):
    cli.main([*map(str, args), "--json"])
    return json.loads(capsys.readouterr().out)


def test_version_and_distribution_agree(capsys):
    config = tomllib.loads(Path("pyproject.toml").read_text())
    assert config["project"]["version"] == __version__
    wheel = config["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert "src/atombench" in wheel["packages"]
    for key in files.SHA256:
        if not key.startswith("src/"):
            name = wheel["force-include"][key]
            assert (
                name == ("atompile/_assets/" if key == files.CREDIT else "atombench/_data/") + key
            )
    for module in ("atompile.cli", "nanollm.cli", "atombench.cli"):
        with pytest.raises(SystemExit) as status:
            importlib.import_module(module).parser().parse_args(["--version"])
        assert status.value.code == 0
        assert capsys.readouterr().out.strip() == f"{module.split('.')[0]} {__version__}"


def test_no_leakage_or_overwrite(capsys, tmp_path, monkeypatch):
    recorded = files.read

    def questions_only(name):
        if name not in (
            files.CREDIT,
            "reports/practice-questions.json",
            *(files.EXAMPLES + x for x in ("questions.jsonl", "rotated.jsonl", "practice.html")),
        ):
            raise AssertionError(name)
        return recorded(name)

    monkeypatch.setattr(practice, "read", questions_only)
    monkeypatch.setattr(files, "read", questions_only)
    monkeypatch.chdir(tmp_path)
    packet = command(capsys, "export", "new")
    assert set(packet) == {
        "questions.jsonl",
        "rotated.jsonl",
        "practice.html",
        "Diamond_Machine_Parts.LICENSE",
        "README.txt",
    }
    for name, n in (("questions.jsonl", 384), ("rotated.jsonl", 288)):
        raw = (tmp_path / "new" / name).read_bytes()
        assert files.digest(raw) == packet[name]
        assert len(raw.splitlines()) == n
    with pytest.raises(FileExistsError):
        files.write_new(tmp_path / "new", {"data": b"new"})
    assert command(capsys, "show", "output.000") == json.loads(
        (tmp_path / "new/questions.jsonl").read_bytes().splitlines()[0]
    )
    with pytest.raises(ValueError):
        files.write_new(tmp_path / "escaped", {"../outside": b"bad"})
    assert not (tmp_path / "outside").exists()


def test_verify_replays_archive(capsys):
    data = command(capsys, "verify")
    result = data["practice"]
    assert result["events"] == 7 and result["questions"] == 384 and result["rotated"] == 288
    assert result["recorded_players"] == 29 and result["recorded_decisions"] == 19488
    assert result["controls"] == 4
    assert set(command(capsys, "list")["players"]) == set(practice.NAMES)


@pytest.mark.parametrize("player", ["base", "sectors.2731503-league", "inkling"])
def test_replay_round_trip(player, capsys, tmp_path):
    folder = tmp_path / "player"
    replay = command(capsys, "replay", player, "--save", folder)
    scored = command(
        capsys,
        "score",
        folder / "answers.jsonl",
        "--rotated",
        folder / "reordered.jsonl",
        "--strict",
    )
    assert scored == replay
    assert scored["issues"] == {"original": {}, "rotated": {}}
    assert scored["original"]["forecast"]["balanced_accuracy"] == 0.5
    assert set(scored["consistency"]) == set(practice.PRIMARY) - {"forecast"}


def test_scoring_rejects_duplicates_bad_probabilities_and_partial_files(tmp_path, capsys):
    raw = b'{"id":"output.000","answer":"A"}\n' * 2
    raw += b'{"id":"forecast.000","answer":"A","probability":true}\n'
    raw += b'{"id":"forecast.001","answer":"A","answer":"B"}\n'
    raw += b'{"id":"forecast.002","answer":"C","probability":1e350}\n'
    raw += b'{"id":"forecast.003","answer":"C","probability":1.25}\n'
    raw += b'{"id":"not-found","answer":"A"}\n'
    raw += b'{"id":"output.001","answer":"D"}\n'
    raw += b"\xff\n"
    path = tmp_path / "incomplete"
    path.write_bytes(raw)
    out = command(capsys, "score", path)
    assert out["issues"]["original"] == {
        "duplicates": 1,
        "unrecognized_ids": 1,
        "missing": 379,
        "invalid": 3,
        "unreadable_lines": 2,
    }
    assert out["original"]["forecast"]["brier"] == 1
    assert out["original"]["output"]["valid"] == 1
    assert out["original"]["repair"]["score"] == 0
    assert "rotated" not in out
    with pytest.raises(SystemExit) as status:
        cli.main(["score", str(path), "--strict", "--json"])
    assert status.value.code == 1
    assert json.loads(capsys.readouterr().out) == out


def test_reordered_choices_follow_hardware(capsys):
    for event in practice.PRIMARY:
        name = event + ".000"
        a = command(capsys, "explain", name)
        if event == "forecast":
            with pytest.raises(ValueError, match="order"):
                practice.explain(name, "rotated")
        else:
            b = command(capsys, "explain", name, "--rotated")
            assert b["options"]["D"] == a["options"]["A"]
            assert sorted(json.dumps(a["options"][i], sort_keys=True) for i in a["best"]) == sorted(
                json.dumps(b["options"][i], sort_keys=True) for i in b["best"]
            )


def test_control_and_roster(capsys):
    data = command(capsys, "board")
    assert set(data) == set(practice.NAMES) | set(practice.CONTROLS)
    for name in practice.CONTROLS:
        scored = command(capsys, "control", name)
        assert data[name] == practice.compact(scored)
    assert data["oracle"]["original"]["forecast"] == 1
    assert data["first"]["original"]["forecast"] == 0.75
    assert "forecast" not in data["rule"]["rotated"]


def test_invalid_file_and_changed_asset(tmp_path, monkeypatch):
    path = tmp_path / "bad"
    path.write_bytes(b"x" * 21)
    monkeypatch.setattr(files, "MAX_BYTES", 20)
    with pytest.raises(ValueError, match="4 MiB"):
        files.response(path)
    with pytest.raises(ValueError, match="regular"):
        files.response(tmp_path)
    monkeypatch.setattr(files, "_get", lambda name: path)
    with pytest.raises(ValueError, match="SHA-256"):
        files.read(files.EXAMPLES + "key.json")
    with pytest.raises(ValueError):
        files.read("unknown")


@pytest.mark.parametrize(
    "arguments",
    [
        ["show", "forecast.000", "--rotated"],
        ["replay", "other"],
        ["control", "any"],
        ["score", "missing.tsv"],
    ],
)
def test_bad_cli_returns_usage(arguments, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(arguments)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "error" in err and "Traceback" not in err


def test_zipapp_reproducible_without_site_packages(tmp_path):
    build = Path("scripts/build_atombench.py").resolve()
    first, second = (tmp_path / f"{name}.pyz" for name in ("a", "b"))

    def run(script, *args):
        return subprocess.check_output(
            [sys.executable, "-I", "-S", script, *args],
            cwd=tmp_path,
            text=True,
            stderr=subprocess.STDOUT,
        )

    run(build, first)
    run(build, second)
    assert files.digest(first.read_bytes()) == files.digest(second.read_bytes())
    with zipfile.ZipFile(first) as app:
        for key in (
            "NOTICE.md",
            "LICENSE",
            files.CREDIT,
            "third_party/Apache-2.0.txt",
            "weights/NOTICE.md",
        ):
            assert app.read(key) == Path(key).read_bytes()
    assert "19,488" in run(first, "verify")
    assert run(first, "replay", "base", "--save", "submit", "--json") == run(
        first, "score", "submit/answers.jsonl", "--rotated", "submit/reordered.jsonl", "--json"
    )
    assert "guaranteed" in run(first, "show", "output.000")
    run(first, "export", "blind")
    assert not (tmp_path / "blind/key.json").exists()
    assert (tmp_path / "blind/practice.html").is_file()
    run(first, "review", "see")
    assert (tmp_path / "see/key.json").is_file()
