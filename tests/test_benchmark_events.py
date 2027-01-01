"""The optional event runner preserves each grader's prompts and answer rules."""

from __future__ import annotations

import io
import json
import sys
from types import SimpleNamespace

import pytest

from atombench import files, runner
from examples.benchmark import events as study


def test_agree():
    summary = study.describe()
    assert summary == study.manifest()
    assert summary["attempts"] == 9024
    assert len(summary["events"]) == 9
    for name, item in summary["events"].items():
        assert item["attempts"] == study.EVENTS[name].prompts
        assert 0 < item["bytes"] <= files.MAX_BYTES


@pytest.mark.parametrize(
    "name,value",
    [
        ("preserve", 4),
        ("inspect-design", 3),
        ("inspect-test", [0] * 48),
        ("sign-forecast", [0.2] * 8),
        ("sign-inspect", [0.125] * 8),
        ("support-repair", "C"),
        ("support-repair", [0.25] * 4),
        ("support-load", [0, 1, 2, 3]),
        ("support-load", [[0.25] * 4] * 4),
        ("torque-bid", 1060),
        ("torque-forecast", [0.9] * 8),
    ],
)
def test_models(name, value):
    e = study.EVENTS[name]
    lib = study.module(name)
    q = {"id": "q"}
    a = {e.field: value}

    def take(x):
        return study.normalize(x, q, e, lib)

    assert take(a) == take(dict(a, id="q")) == dict(id="q", **a)
    for item in (
        None,
        True,
        {"id": "q"},
        dict(a, id="other"),
        dict(a, extra=value),
        {e.field: False},
    ):
        assert take(item) == {"id": "q", e.field: None}
    if name == "inspect-test":
        assert take({"checks": [3] * 47 + [True]})["checks"] == [3] * 47 + [None]


def test_retained(tmp_path):
    folder = tmp_path / "bids"
    sent = []

    def reply(msg):
        sent.append(msg)
        if len(sent) == 2:
            return {"id": "shifted", "torque_pN_nm": 1060}
        return {"torque_pN_nm": 0}

    note = study.collect("torque-bid", folder, reply, study.EXAMPLE)
    assert all(set(q) == {"prompt", "reply", "id"} for q in sent)
    assert [q["id"] for q in sent] == [f"direct-{i:02d}" for i in range(4)]
    assert [
        json.loads(s)["torque_pN_nm"] for s in (folder / "answers.jsonl").read_bytes().splitlines()
    ] == [0, None, 0, 0]
    data = study.inspect(folder)
    assert data["run"] == note and data["attempts"] == 4 and data["empty_or_malformed"] == 1
    assert "result" not in data and data["elapsed_ms"]["median"] >= 0
    if not data["grade_available"]:
        with pytest.raises(ValueError, match="pending"):
            study.inspect(folder, grade=True)
    with pytest.raises(FileExistsError):
        study.collect("torque-bid", folder, reply, study.EXAMPLE)
    assert len(sent) == 4
    path = folder / "answers.jsonl"
    body = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(reversed(body)))
    with pytest.raises(ValueError, match="Different"):
        study.inspect(folder)
    note["files"]["answers.jsonl"] = files.digest(path.read_bytes())
    (folder / "run.json").write_bytes(files.encode(note))
    with pytest.raises(ValueError, match="Malformed"):
        study.inspect(folder)


def test_fault(tmp_path):
    folder = tmp_path / "attempt"

    def reply(_):
        raise RuntimeError("interruption")

    with pytest.raises(ValueError):
        study.collect("torque-bid", folder, reply, dict(study.EXAMPLE, secret="ignored"))
    assert not folder.exists()
    with pytest.raises(RuntimeError):
        study.collect("torque-bid", folder, reply, study.EXAMPLE)
    assert folder.is_dir() and not (folder / "run.json").exists()


def test_pipe(monkeypatch, tmp_path):
    def stream(buf=b""):
        return SimpleNamespace(buffer=io.BytesIO(buf))

    config = tmp_path / "settings.json"
    config.write_text(json.dumps(study.EXAMPLE))
    destination = tmp_path / "control"
    inputs = stream(
        b'{"torque_pN_nm":1000}\nwrong\n{"torque_pN_nm":0,"torque_pN_nm":0}\n{"torque_pN_nm":true}\n'
    )
    out = stream()
    with monkeypatch.context() as m:
        m.setattr(sys, "stdin", inputs)
        m.setattr(sys, "stdout", out)
        study.main(["run", "torque-bid", str(destination), "--settings", str(config)])
        with pytest.raises(ValueError, match="closed"):
            study.receive({})
        m.setattr(sys, "stdin", stream(b" " * 4096 + b"\n"))
        with pytest.raises(ValueError, match="4096"):
            study.receive({})
    assert study.inspect(destination)["empty_or_malformed"] == 3
    messages = [json.loads(v) for v in out.buffer.getvalue().splitlines()]
    assert messages[0] == study.request(
        study.packet("torque-bid")[2][0], study.EVENTS["torque-bid"]
    )
    assert messages[4:] == [{}, {}]


def test_standalone_export(capsys, tmp_path):
    folder = tmp_path / "export"
    study.main(["export", "sign-forecast", str(folder)])
    proof = json.loads(capsys.readouterr().out)
    assert set(proof) == {"questions.jsonl", "event.json", "Diamond_Machine_Parts.LICENSE"}
    doc = json.loads((folder / "event.json").read_bytes())
    assert proof["questions.jsonl"] == doc["sha256"]
    raw = (folder / "questions.jsonl").read_bytes()
    assert len(raw.splitlines()) == 784 and len(raw) == doc["bytes"]
    assert all(set(json.loads(row)) == {"id", "prompt"} for row in raw.splitlines())
    with pytest.raises(ValueError):
        study.manifest(folder / "event.json")


def test_only_explicit_grade(monkeypatch, tmp_path):
    real = study.module

    def gated(name):
        lib = real(name)
        if name == "preserve":
            lib["answer_key"] = lambda *a: pytest.fail("Read answers early")
        return lib

    monkeypatch.setattr(study, "module", gated)
    study.collect("preserve", tmp_path / "attempt", lambda _: {"move": 1}, runner.EXAMPLE)
    assert study.inspect(tmp_path / "attempt")["attempts"] == 2048
    monkeypatch.setattr(study, "module", real)
    graded = study.inspect(tmp_path / "attempt", grade=True)
    assert graded["result"]["score"]["valid"] == 2048
    assert graded["result"]["score"]["invalid"] == 0
