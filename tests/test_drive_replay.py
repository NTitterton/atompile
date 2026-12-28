"""Compare trace export to the eight launches and verify the standalone replay."""

import argparse
import base64
import copy
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from nanollm import commands
from nanollm.rival import bench, game, steady
from nanollm.workshop import drive_replay as player
from nanollm.workshop import drive_view as view
from nanollm.workshop import tooth_rows as rows


def parse(args):
    p = argparse.ArgumentParser()
    commands.configure(p, "drives")
    return p.parse_args(args)


def test_input_modes(tmp_path):
    args = parse([str(tmp_path / "pair")])
    original = player.choose(args)
    assert original["workers"] == 1
    assert tuple(original["machine"]) == player.MACHINE
    example = game.Installation(*original["installation"])
    path = tmp_path / "request.json"
    b = game.openings()[1]
    old = bench.brief(b, example)
    path.write_text(json.dumps(old))
    args = parse(
        ["pairs", "--request", str(path), "--rows", "64", "963", "--clock", "15", "--span", "81"]
    )
    item = player.choose(args)
    assert item["machine"] == [64, 963, 81.0, -2.0, 15]
    for v in (example, game.Installation(7, 1, -1, -1, 1, 1)):
        m = rows.Design(*item["machine"])
        saved = player.brief(m, v)
        assert player.request(saved) == (m, v)
        wrong = copy.deepcopy(saved)
        wrong["normalized"][0] = 1
        with pytest.raises(ValueError, match="disagree"):
            player.request(wrong)
        saved.pop("normalized")
        assert player.request(saved)[0] == m
    path.write_text(json.dumps({**old, "normalized": example.vector}))
    with pytest.raises(ValueError):
        player.choose(args)
    with pytest.raises(FileExistsError):
        player.run(parse([str(tmp_path)]))


@pytest.mark.parametrize("part", ["S8", "H16"])
def test_mask_command(part, tmp_path, capsys):
    parser = argparse.ArgumentParser()
    commands.configure(parser, "cuts")
    report = tmp_path / "masks.json"
    commands.cuts(parser.parse_args([part, "--all-rows", "--report", str(report)]))
    assert "Mask" in capsys.readouterr().out
    all_rows = json.loads(report.read_bytes())["variants"]
    inv = rows.inventory(part)
    assert [r["mask"] for r in all_rows] == list(inv.masks)
    assert {
        r["original_edit"]: r["mask"] for r in all_rows if r["original_edit"] is not None
    } == inv.legacy


def test_offline_frames(tmp_path, monkeypatch):
    folder = tmp_path / "record"
    packet = player.choose(parse([str(folder), "--workers", "2"]))
    # Use the original example over one pitch to test every warm and cold start.
    prior = game.settings()
    short = {**prior, "test": {"dt": 0.02, "pitches": 1}}
    monkeypatch.setattr(game, "settings", lambda: short)
    design = rows.Design(*packet["machine"])
    stress = game.Installation(*packet["installation"])
    info = player.record(folder, packet)
    view.write(folder, info, folder / "drives.html")
    with ThreadPoolExecutor(2) as pool:
        expected = rows.evaluate(pool, design, stress, short["test"])
    page = (folder / "drives.html").read_text()
    fragment = page.split('<script id="payload" type="application/json">')[1].split("</script>")[0]
    assert "fetch(" not in page and "script src=" not in page
    assert view.MARK not in page and len(page) < 1_000_000
    payload = json.loads(fragment)
    assert len(base64.b64decode(payload["z"])) == info["geometry"]["sites"]
    for drive in rows.DRIVES:
        for case, row in zip(steady.CASES, expected[drive], strict=True):
            q = info["runs"][drive][case]
            assert q["result"] == row
            item = payload["cases"][drive][case]
            assert item["passed"] == row["admissible"]
            data = np.frombuffer(base64.b64decode(item["motion"]), dtype="<f4").reshape(-1, 7)
            assert data[-1, 0] == pytest.approx(row["elapsed_ps"])
            assert data[:, 5].min() == pytest.approx(row["min_r_over_sigma"])
            assert data[:, 6].max() == pytest.approx(row["peak_reaction_nn"])
            gap = item["contact"]
            assert gap["distance"] / gap["sigma"] == pytest.approx(row["min_r_over_sigma"])
            i, j = gap["sites"][:2]
            assert i[2] == 0 and j[2] == 1 and i[0] < j[0]
            assert j[3] - i[3] == pytest.approx(gap["distance"], abs=1.1e-6)
    with pytest.raises(FileExistsError):
        view.write(folder, info, folder / "drives.html")
    info["runs"]["speed"]["warm_forward"]["inspection"]["file"] = "../other.npz"
    with pytest.raises(ValueError, match="Changed"):
        view.payload(folder, info)


def test_unseated_pair_stays_unseated():
    result = dict(steps=0, status="unseated", admissible=False, failed=["unseated"])
    entry = dict(result=result, inspection=None)
    out = view.observation(None, "speed", "warm_forward", entry, None, None, None, None)
    assert out == dict(status="unseated", failures=["unseated"], passed=False)
    result.update(status="completed")
    with pytest.raises(ValueError, match="Missing"):
        view.observation(None, "speed", "warm_forward", entry, None, None, None, None)


def test_choose_published_installation(tmp_path, monkeypatch):
    from dataclasses import asdict

    import pyarrow as pa
    import pyarrow.parquet as pq

    from atompile import guide, tables
    from atompile.fetch import digest
    from atompile.snapshot import Snapshot

    root = tmp_path / "two-drives"
    key = "data/panels/test/first.parquet"
    file = root / key
    file.parent.mkdir(parents=True)
    stress = game.Installation(*player.EXAMPLE)
    case = dict(
        id="test.0001",
        stage="test",
        candidate=3,
        build=dict(zip(player.FIELDS, player.MACHINE, strict=True)),
        installation=asdict(stress),
        labels=["catalog", "remount"],
        passed=5,
        speed_passed=4,
        torque_passed=1,
    )
    cases = [
        case,
        dict(case, id="refine.0001", stage="refine"),
        dict(case, candidate=4, labels=["new"], passed=7, speed_passed=3, torque_passed=4),
    ]
    pq.write_table(pa.Table.from_pylist(cases), file)
    meta = dict(
        config="panels", split="test", bytes=file.stat().st_size, rows=3, sha256=digest(file)
    )
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(dict(counts={"panels": {"test": 3}}, files={key: meta})))
    sha = digest(manifest)
    db = Snapshot(root, sha256=sha)
    monkeypatch.setattr(guide, "read", lambda: {"editions": {"two-drives": dict(manifest=sha)}})
    calls = []
    monkeypatch.setattr(tables, "obtain", lambda *a, **k: calls.append((a, k)))
    args = ["simulation", "--role", "catalog", "--installation", "1", "--tables", str(tmp_path)]
    packet = player.choose(parse(args))
    assert not calls
    assert packet["source"] == dict(
        kind="two-drives",
        manifest=sha,
        id="test.0001",
        role="catalog",
        candidate=3,
        archived_passed=dict(speed=4, torque=1),
        original=list(player.MACHINE),
    )
    assert tuple(packet["machine"]) == player.MACHINE and packet["installation"] == stress.vector
    other = player.choose(parse([*args, "--rows", "64", "963", "--panel", "refine", "--download"]))
    assert calls == [(("two-drives",), dict(tables=[("panels", "test")], out=tmp_path, limit_mb=2))]
    assert other["installation"] == packet["installation"]
    assert other["source"]["id"] == "refine.0001"
    assert other["machine"][0] == 64 and other["source"]["original"] == list(player.MACHINE)
    assert player.panel_request(db, "remount", "test", 1)[2]["candidate"] == 3
    assert player.panel_request(db, "new", "test", 1)[2]["archived_passed"] == dict(
        speed=3, torque=4
    )
    with pytest.raises(ValueError, match="Expected one"):
        player.panel_request(db, "ancestor", "test", 1)
    for flags in [["--installation", "1"], ["--tables", str(tmp_path)], ["--download"]]:
        with pytest.raises(ValueError, match="require --role"):
            player.choose(parse(["result", *flags]))
    for panel, n in player.SIZES.items():
        with pytest.raises(ValueError, match="installation must"):
            player.choose(
                parse(
                    [
                        "result",
                        "--panel",
                        panel,
                        "--installation",
                        str(n),
                        "--role",
                        "model",
                        "--download",
                    ]
                )
            )
    assert len(calls) == 1
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Different snapshot"):
        player.choose(parse(args))


def test_published_role_rejects_ambiguous_or_inconsistent_rows():
    from types import SimpleNamespace

    import pyarrow as pa

    def check(rows):
        db = SimpleNamespace(batches=lambda *args: [pa.RecordBatch.from_pylist(rows)])
        player.panel_request(db, "mount", "endurance", 0)

    example = dict(
        id="endurance.0000",
        stage="endurance",
        labels=["mount"],
        build={},
        passed=7,
        speed_passed=4,
        torque_passed=4,
    )
    with pytest.raises(ValueError, match="Expected one"):
        check([example, example])
    with pytest.raises(ValueError, match="Inconsistent"):
        check([example])
