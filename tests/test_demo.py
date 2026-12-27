"""The wheel demo needs only bundled data and a private copy of the kernels."""

import gzip
import json
import shutil

import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from nanollm import cli, demo, reference
from nanollm.gears import parts
from nanollm.replay import Recorded


def test_stock_parts_and_model(tmp_path):
    demo.inputs(tmp_path, demo.DRIVE_PREVIEW.parents[2])
    table = pq.ParquetFile(tmp_path / parts.REFERENCE)
    assert table.num_row_groups == 2
    assert table.schema_arrow.equals(reference.REFERENCE)
    for i, key in enumerate(("S8", "S16")):
        row = table.read_row_group(i).to_pylist()[0]
        assert row["source_sha256"] == demo.PARTS[key]
        assert row["source_path"] == parts.PARTS[key][0]
        assert row["n_atoms"] == (4518, 11306)[i]
        if parts.REFERENCE.is_file():
            original = pq.ParquetFile(parts.REFERENCE)
            paths = original.read(columns=["source_path"]).column(0).to_pylist()
            assert original.read_row_group(paths.index(row["source_path"])).to_pylist() == [row]
    policy = Recorded.open(
        tmp_path / demo.RECORD, "assembly", json.loads((tmp_path / demo.BRIEF).read_bytes())
    )
    assert [len(row["codes"]) for row in policy.data["fields"]] == [44, 44, 9, 7, 16]
    assert digest(tmp_path / demo.NOTICE) == demo.FILES[demo.NOTICE]


def test_bundled_data_is_pinned(tmp_path):
    source = tmp_path / "src"
    for key in demo.FILES:
        (source / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(demo.DRIVE_PREVIEW.parents[2] / key, source / key)
    cad = source / "examples/drive/S8.mmp.gz"
    cad.parent.mkdir()
    cad.write_bytes(gzip.compress(b"replacement"))
    with pytest.raises(ValueError, match="CAD"):
        demo.inputs(tmp_path / "data", source)
    (source / demo.RECORD).write_bytes(b"{}")
    with pytest.raises(ValueError, match="input"):
        demo.inputs(tmp_path / "other", source)


def test_cli_arguments_and_isolation(tmp_path, monkeypatch):
    move = ["001", "102", "204", "303", "404"]
    dest = tmp_path / "demo"
    args = cli.parser().parse_args(["demo", str(dest), "--program", *move, "--challenge"])
    assert args.program == move and args.challenge and args.workers == 2
    monkeypatch.setenv("CC", str(tmp_path / "absent-cc"))
    with pytest.raises(RuntimeError, match="C11"):
        cli.run(args)
    assert not list(tmp_path.iterdir())
    dest.mkdir()
    with pytest.raises(FileExistsError):
        demo.run(dest)
    with pytest.raises(ValueError, match="workers"):
        demo.run(tmp_path / "new", workers=0)
    with pytest.raises(ValueError, match="codes"):
        demo.run(tmp_path / "new", ["../", "100", "200", "300", "400"])
    with pytest.raises(ValueError, match="Unknown code"):
        demo.run(tmp_path / "new", ["000", "100", "200", "300", "499"])
    assert list(tmp_path.iterdir()) == [dest]


def test_compare_three_steps(monkeypatch, tmp_path, capsys):
    from pathlib import Path
    from types import SimpleNamespace

    from atompile.fetch import atomic_json
    from nanollm.gears import panel, transfer

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import compare_demo as check

    cases = panel.conditions(json.loads(demo.CONDITIONS.read_bytes()), SimpleNamespace(load=900))
    del cases["half_step"]
    programs = {
        "greedy": ["000", "100", "200", "306", "400"],
        "adjusted": ["053", "159", "200", "306", "400"],
    }
    intervals = list(check.demo_trials.INTERVALS)
    study = dict(
        version="demo-steps-v1",
        script=digest(Path(check.demo_trials.__file__)),
        intervals_ps=intervals,
        compiled="first",
        proposals=programs,
        source=transfer.source_hashes(),
        trials=dict.fromkeys(programs, cases),
        files=dict.fromkeys(programs, {"pair.xyz": "xyz", "pair.mol": "mol"}),
    )
    entries = [
        dict(
            design=name,
            case=case,
            dt_ps=dt,
            trial=dict(
                status="unseated",
                reason="example",
                steps=0,
                accurate=False,
                admissible=False,
                utility=-1.0,
            ),
            matches=True if dt == 0.01 or (case == "nominal" and dt == 0.005) else None,
        )
        for name in programs
        for case in cases
        for dt in intervals
    ]
    first, second = tmp_path / "x.json", tmp_path / "y.json"

    def save(path):
        atomic_json(path, dict(study=study, results=entries))

    save(first)
    with pytest.raises(ValueError, match="distinct builds"):
        check.compare(first, first)
    study["compiled"] = "second"
    save(second)
    check.compare(first, second)
    assert "30 of 30" in capsys.readouterr().out
    entries[0]["trial"]["admissible"] = True
    save(second)
    with pytest.raises(ValueError, match="Unseated"):
        check.load(second)
    entries[0]["trial"]["admissible"] = False
    entries[0]["matches"] = False
    save(second)
    with pytest.raises(ValueError, match="Unmatched"):
        check.load(second)
    entries.pop(0)
    save(second)
    with pytest.raises(ValueError, match="Missing"):
        check.load(second)


def test_command_directory_is_complete_and_each_help_page_renders():
    import argparse
    from collections import Counter

    parser = cli.parser()
    actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    assert len(actions) == 1
    choices = actions[0].choices
    names = [*cli.START, *(name for group in cli.MORE.values() for name in group.split())]
    assert Counter(names) == Counter(choices.keys())
    help_text = parser.format_help()
    short, rest = help_text.split("Other commands")
    assert all(name in short.split() for name in cli.START)
    assert all(group in rest for group in cli.MORE.values())
    for name, child in choices.items():
        assert name in child.format_help()
