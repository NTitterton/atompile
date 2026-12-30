"""Protocol tests use a fixed choice and no model service."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from atombench import cli, files, practice, runner


@pytest.mark.parametrize(
    "bad",
    [
        {"revision": ""},
        {"hardware": "bad\nline"},
        {"api_token": "no"},
        {"cost_usd": -1},
        {"cost_usd": False},
        {"cost_usd": float("inf")},
        {"batch_size": True},
        {"batch_size": 2},
    ],
)
def test_run_metadata(bad):
    with pytest.raises(ValueError):
        runner.settings(dict(runner.EXAMPLE, **bad))


def test_callback_one_prompt_no_key(tmp_path, monkeypatch, capsys):
    seen = []

    def choice(prompt):
        assert type(prompt) is str
        seen.append(prompt)
        return {"answer": "A"}

    def no_key():
        raise AssertionError("Unexpected grade")

    root = tmp_path / "new"
    with monkeypatch.context() as clean:
        clean.setattr(practice, "key", no_key)
        record = runner.collect(root, choice, runner.EXAMPLE)
    assert seen == [q["prompt"] for view in practice.ANSWERS for q in practice.questions(view)]
    assert set(record["files"]) == {"answers.jsonl", "reordered.jsonl", "timing.jsonl"}
    assert len(seen) == 672
    cli.main(["inspect", str(root), "--json"])
    book = json.loads(capsys.readouterr().out)
    assert book["run"] == record
    assert book["attempts"] == {"original": 384, "rotated": 288}
    assert book["scores"].pop("issues") == {"original": {}, "rotated": {}}
    assert book["scores"] == practice.control("first")
    assert book["elapsed_ms"]["p95"] >= book["elapsed_ms"]["median"] >= 0
    with pytest.raises(FileExistsError):
        runner.collect(root, choice, runner.EXAMPLE)
    assert len(seen) == 672
    with (root / "answers.jsonl").open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match="Different"):
        runner.inspect(root)


def test_false_timing_row_even_with_new_digest(tmp_path):
    folder = tmp_path / "timing"
    summary = runner.collect(folder, lambda _: {"answer": "E"}, dict(runner.EXAMPLE, cost_usd=None))
    timing = folder / "timing.jsonl"
    lines = timing.read_bytes().splitlines(keepends=True)
    lines[0], lines[1] = lines[1], lines[0]
    changed = b"".join(lines)
    timing.write_bytes(changed)
    summary["files"]["timing.jsonl"] = files.digest(changed)
    (folder / "run.json").write_bytes(files.encode(summary))
    with pytest.raises(ValueError, match="timing"):
        runner.inspect(folder)


def test_incomplete_and_invalid_responses(tmp_path):
    path = tmp_path / "invalid"
    replies = iter(
        [
            None,
            {"answer": "a"},
            {"answer": "B", "id": "output.002"},
            {"answer": "F", "extra": "text"},
        ]
    )
    runner.collect(path, lambda _: next(replies, {"answer": "A"}), runner.EXAMPLE)
    book = runner.inspect(path)
    assert book["scores"]["issues"]["original"] == {"invalid": 4}
    assert book["scores"]["original"]["output"]["valid"] == 44
    assert book["scores"]["original"]["output"]["cases"] == 48
    incomplete = tmp_path / "no-answers"

    def interrupt(prompt):
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError):
        runner.collect(incomplete, interrupt, runner.EXAMPLE)
    assert not (incomplete / "run.json").exists()
    with pytest.raises(FileNotFoundError):
        runner.inspect(incomplete)


def test_standard_streams_in_zipapp(tmp_path):
    build = Path("scripts/build_atombench.py").resolve()
    target = tmp_path / "run.pyz"
    prefix = [sys.executable, "-I", "-S"]
    subprocess.run([*prefix, build, target], cwd=tmp_path, check=True)

    def invoke(*args, stdin=b""):
        return subprocess.run(
            [*prefix, target, *args], cwd=tmp_path, capture_output=True, input=stdin, timeout=60
        )

    settings = invoke("settings")
    assert settings.returncode == 0 and json.loads(settings.stdout) == runner.EXAMPLE
    (tmp_path / "metadata.json").write_bytes(settings.stdout)
    data = b'{"answer":"A"}\n'
    run = invoke(
        "run",
        "first",
        "--settings",
        "metadata.json",
        stdin=b'bad\n{"answer":"A","answer":"E"}\n' + data * 670,
    )
    assert run.returncode == 0
    prompts = [json.loads(raw) for raw in run.stdout.splitlines()]
    assert len(prompts) == 672 and all(set(q) == {"prompt"} for q in prompts)
    assert prompts[0]["prompt"] == practice.questions("original")[0]["prompt"]
    inspect = invoke("inspect", "first", "--json")
    assert inspect.returncode == 0
    assert json.loads(inspect.stdout)["scores"]["issues"]["original"] == {"invalid": 2}
    for k, raw in enumerate((data, b"x" * 4100, b'{"answer":"A"}')):
        early = invoke("run", f"stopped{k}", "--settings", "metadata.json", stdin=raw)
        assert early.returncode == 2 and b"Traceback" not in early.stderr
        assert not (tmp_path / f"stopped{k}" / "run.json").exists()
