"""The first placement must run from the installed package without a data checkout."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm import cli, demo
from nanollm import placement as p

ROOT = demo.DRIVE_PREVIEW.parents[2]
STOCK = json.loads((ROOT / demo.CONDITIONS).read_bytes())["brief"]


def run(dest, *args):
    cli.run(cli.parser().parse_args(["place", str(dest), *map(str, args)]))


def test_grid_and_provenance(tmp_path):
    for name, expected in p.PINS.items():
        assert digest(ROOT / name) == expected
    m = p.table(ROOT / p.GRID)
    assert m.mesh == "S8-S16" and len(m.values) == 19
    assert all(v.shape == (3, 25, 13, 6, 2) for v in m.values.values())
    damaged = tmp_path / "table.npz"
    damaged.write_bytes((ROOT / p.GRID).read_bytes()[:-1])
    with pytest.raises(ValueError, match="Changed placement"):
        p.table(damaged)


def test_full_budget_in_empty_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CC", "no-compiler")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    dest = Path("my drive")
    run(dest, "--budget", 5, "--compare-all", "--no-xyz")
    assert list(tmp_path.iterdir()) == [tmp_path / dest]
    assert "15/36" in capsys.readouterr().out
    assert not (dest / "design.xyz").exists()
    assert digest(dest / demo.NOTICE.name) == demo.FILES[demo.NOTICE]
    report = json.loads((dest / "design.json").read_bytes())
    conditions = json.loads((dest / "conditions.json").read_bytes())
    assert conditions["mode"] == "recorded"
    assert conditions["design_sha256"] == digest(dest / "design.json")
    assert report["controllers"]["recorded"] == p.PINS[p.STOCK]
    assert report["best"] == "301" and report["all_conditions_pass"] is False
    assert [a["code"] for a in report["attempts"]] == ["302", "202", "301", "220", "201"]
    assert report["language"]["moves"] == [a["code"] for a in report["attempts"]]
    for attempt, n in zip(report["attempts"], (15, 10, 16, 3, 9), strict=True):
        row = conditions["trials"][attempt["code"]]
        assert len(row) == 36 and sum(t["passed"] for t in row) == n
        assert all(not t["passed"] or t["accurate"] for t in row)
        assert {t["load_pn_nm"] for t in row} == {810, 1820}
        assert {t["pitch_ps"] for t in row} == {18, 54}
        assert (
            len(
                {
                    (t["span_angstrom"], t["axial_angstrom"], t["load_pn_nm"], t["pitch_ps"])
                    for t in row
                }
            )
            == 36
        )
        (center,) = [t for t in row if t["nominal"]]
        assert all(center[k] == v for k, v in attempt["placement"].items() if k != "mesh")
        assert center["score"] == attempt["nominal"]
        assert attempt["fraction"] == pytest.approx(n / 36)
        scores = np.array([t["score"] for t in row])
        assert attempt["utility"] == pytest.approx(
            0.25 * center["score"] + 0.25 * scores.mean() + 0.5 * scores.min()
        )
    menu = json.loads((dest / "menu.json").read_bytes())
    entries = menu["placements"]
    assert len(entries) == len({a["code"] for a in entries}) == 75
    assert menu["most_passed"] == ["440"] and menu["best_utility"] == "440"
    assert menu["nominal"] == 25 and menu["all_conditions"] == 0
    assert entries[0]["passed"] == 18 and entries[0]["proposal"] is None
    assert entries[menu["selected_rank"] - 1]["code"] == report["best"]
    assert [t["utility"] for t in entries] == sorted((t["utility"] for t in entries), reverse=True)
    assert {a["proposal"] for a in entries} == {None, 1, 2, 3, 4, 5}
    with pytest.raises(FileExistsError):
        run(dest)


def test_manual_and_live_share_the_brief_boundary(tmp_path):
    changed = tmp_path / "custom.json"
    changed.write_text(json.dumps({**STOCK, "load": -810, "goal": "reaction", "pitch": 18}))
    dest = tmp_path / "manual"
    with pytest.raises(ValueError, match="changed brief"):
        run(dest, "--brief", changed)
    run(dest, "--brief", changed, "--opening", "400", "--no-xyz")
    r = json.loads((dest / "design.json").read_bytes())
    assert r["language"] is None and r["best"] == "400"
    assert not (dest / "menu.json").exists()
    cases = json.loads((dest / "conditions.json").read_bytes())
    assert cases["mode"] == "manual"
    row = cases["trials"]["400"]
    assert {t["load_pn_nm"] for t in row} == {-810, -1820}
    assert [t["pitch_ps"] for t in row if t["nominal"]] == [18]
    for args in (
        ["--opening", "1"],
        ["--opening", "443"],
        ["--opening", "110", "--budget", "2"],
        ["--checkpoints", tmp_path],
    ):
        with pytest.raises(ValueError):
            run(tmp_path / "invalid", *args)
    for spec in (
        [],
        dict(STOCK, load=True),
        dict(STOCK, mesh="S8-S8"),
        dict(STOCK, start=23),
        dict(STOCK, extra=1),
    ):
        with pytest.raises(ValueError):
            p.check(spec)
    info = json.loads((ROOT / p.MODELS).read_bytes())["gpt-oss"]
    descriptor = dict(model="gpt-oss", revision=info["revision"], choice={})
    for cfg, msg in [
        (None, "placement adapter"),
        ({**descriptor, "choice": {"format": "local-force-v1"}}, "placement adapter"),
        (descriptor, "Missing local"),
    ]:
        (tmp_path / "designer.json").write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match=msg):
            run(tmp_path / "invalid", "--adapter", tmp_path, "--checkpoints", tmp_path)
    assert not (tmp_path / "invalid").exists()


def test_seated_geometry_uses_the_same_choice(tmp_path):
    dest = tmp_path / "seated"
    run(dest)
    doc = json.loads((dest / "design.json").read_bytes())
    assert doc["best"] == "302" and len(doc["attempts"]) == 1
    assert doc["structure"]["sha256"] == digest(dest / "design.xyz")
    assert (dest / "design.xyz").read_text().splitlines()[0] == "15824"
    assert doc["structure"]["first_atoms"] == 4518
    assert doc["structure"]["second_atoms"] == 11306
