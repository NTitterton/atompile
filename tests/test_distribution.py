"""The installed command can inspect 1.0.0 completely offline."""

import json
import sys
from pathlib import Path

import pytest

from atompile import cli, distribution, integrity
from atompile.fetch import digest


def call(*args):
    return cli.run(cli.parser().parse_args(["release", *map(str, args)]))


def test_installed_metadata(capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    call("--json")
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 13
    assert data == json.loads(Path("reports/hub-1.0.0.json").read_bytes())["snapshots"]
    assert data["atompile"]["tag"] == "v1.0.0"
    call("nanollm", "machines")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("nanollm") and lines[1].startswith("machines")
    assert lines[1].endswith("nicktitterton/atompile")


def test_tamper_detection(tmp_path, monkeypatch):
    fake = tmp_path / "release.json"
    fake.write_bytes(distribution.INDEX.read_bytes() + b" ")
    monkeypatch.setattr(distribution, "INDEX", fake)
    with pytest.raises(ValueError, match="Modified"):
        call("atompile")


@pytest.mark.parametrize(
    "args",
    [
        ("--get",),
        ("--verify",),
        ("../other",),
        ("--get", "preferences", "atompile"),
        ("--get", "nanollm", "nanollm-motor", "--limit-mb", 99),
        ("--get", "nanollm", "--limit-mb", -1),
        ("--verify", "atombench"),
    ],
)
def test_no_partial_transfer(tmp_path, monkeypatch, args):
    monkeypatch.setattr(distribution, "restore", lambda *_a, **_k: pytest.fail("Unexpected access"))
    with pytest.raises(ValueError):
        call(*args, "--out", tmp_path)
    assert not list(tmp_path.iterdir())


def test_checked_local_copy(tmp_path, monkeypatch, capsys):
    row = distribution.inventory()["atombench"]
    directory = tmp_path / "atombench"
    directory.mkdir()
    (directory / "README.md").write_bytes(b"test")
    (directory / "labels").write_bytes(b"mock")
    doc = directory / "manifest.json"
    doc.write_text(
        json.dumps(
            dict(
                counts={"test": 1},
                readme_sha256=digest(directory / "README.md"),
                files={"labels": dict(bytes=4, sha256=digest(directory / "labels"))},
            )
        )
    )
    expected = integrity.verify(directory, sha256=digest(doc))
    row.update(bytes=expected["bytes"], files=expected["files"], manifest=expected["sha256"])
    monkeypatch.setattr(distribution, "inventory", lambda: {"atombench": row})
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    for op in ("--verify", "--get"):
        call(op, "atombench", "atombench", "--out", tmp_path, "--json")
        assert json.loads(capsys.readouterr().out) == {"atombench": row}
    (directory / "labels").write_bytes(b"oops")
    for op in ("--verify", "--get"):
        with pytest.raises(ValueError, match="Changed"):
            call(op, "atombench", "--out", tmp_path)


def test_checked_transfer(tmp_path, monkeypatch):
    rows = distribution.inventory()
    done = []

    def checked(name, out, ref, expected, *, workers):
        assert ref["archive"] == rows[name]["revision"] and workers == 2
        assert out == tmp_path
        assert expected["sha256"] == rows[name]["manifest"]
        done.append(name)
        return expected

    monkeypatch.setattr(distribution, "restore", checked)
    call(
        "--get",
        "atompile",
        "nanollm",
        "nanollm",
        "--limit-mb",
        44000,
        "--workers",
        2,
        "--out",
        tmp_path,
    )
    assert done == ["atompile", "nanollm"]


def test_need_hub_to_download(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(RuntimeError, match="hub extra"):
        call("--get", "atombench", "--out", tmp_path)
