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
