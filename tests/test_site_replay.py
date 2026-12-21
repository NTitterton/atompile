"""The small contact archive can be checked without downloads or accelerators."""

import gzip
import json
from pathlib import Path

import pytest

from atompile.fetch import digest
from nanollm import cli, commands, site_replay, sites

ROOT = Path("examples/contacts")
FILE = ROOT / "native.json.gz"
BASE = Path("reports/fragment-transfer.json")


def test_every_site_and_orientation():
    data = site_replay.load(FILE)
    stats = json.loads(BASE.read_bytes())
    assert data["verification"] == digest(BASE) and data["designer"] == stats["designer"]
    views = 0
    correct = {task: 0 for task in sites.TASKS}
    for sha, name in data["frames"].items():
        xyz = ROOT / f"{name}.xyz"
        assert digest(xyz) == sha
        atoms = sites.read_xyz(xyz)
        for i in range(32):
            for task in sites.TASKS:
                kwargs = {"shell": dict(cutoff=1.65), "force": dict(method=stats["method"])}.get(
                    task, {}
                )
                q = sites.prepare(*atoms, i, task, **kwargs)
                r = site_replay.lookup(data, sha, q, 1)
                correct[task] += int(r["measured_answer"] == r["prediction"]["answer"])
                if i in ((7, 20, 28) if "15558" in name else (5, 21, 31)):
                    views += 24
                    assert site_replay.lookup(data, sha, q, 24)["prediction"]["rotations"] == 24
                else:
                    views += 1
                    with pytest.raises(ValueError, match="three contact"):
                        site_replay.lookup(data, sha, q, 24)
    assert views == stats["views"] == 1616
    assert correct == {
        k: v["selected"]["correct"] for k, v in stats["summary"]["all_native"].items()
    }


def test_wrong_observation_fails(tmp_path):
    data = site_replay.load(FILE)
    key, name = next(iter(data["frames"].items()))
    q = sites.prepare(
        *sites.read_xyz(ROOT / f"{name}.xyz"), 0, "force", method="Not the archived method"
    )
    with pytest.raises(ValueError, match="site question"):
        site_replay.lookup(data, key, q, 1)
    with pytest.raises(ValueError, match="archived XYZ"):
        site_replay.lookup(data, "other", q, 1)
    record = json.loads(gzip.decompress(FILE.read_bytes()))
    record["data"]["designer"] = "another"
    path = tmp_path / "other.gz"
    path.write_bytes(gzip.compress(json.dumps(record).encode()))
    with pytest.raises(ValueError, match="damaged"):
        site_replay.load(path)
    path.write_bytes(gzip.compress(b"A" * 2000001))
    with pytest.raises(ValueError, match="Oversized"):
        site_replay.load(path)


def test_steps_in_frozen_frame(capsys):
    p = cli.parser()
    args = p.parse_args(
        [
            "query",
            str(ROOT / "h15558-2-damped.xyz"),
            "--center",
            "28",
            "--task",
            "force",
            "--method",
            "PBE-D3(BJ)/def2-SVP",
            "--recorded",
            str(FILE),
            "--rotations",
            "24",
        ]
    )
    commands.run(args)
    row = json.loads(capsys.readouterr().out)
    assert row["measured_answer"] == "-z" and row["prediction"]["answer"] == "+z"
    steps = row["prediction"]["xtb_displacements"]
    assert [s["step_angstrom"] for s in steps] == [0.005, 0.025]
    assert [s["change_ev"] for s in steps] == pytest.approx([0.01296598339, 0.06797578633])
