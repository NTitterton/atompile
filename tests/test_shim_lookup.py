"""Check the standalone nearest-neighbor policy against the committed training rules."""

import json

import numpy as np
import pytest

from atompile import cli, guide
from atompile import shim_lookup as pick
from atompile import shim_results as results
from atompile.snapshot import Snapshot
from nanollm.workshop import drive_replay, shim_archive, shim_audit, shims


@pytest.fixture(scope="module")
def games():
    rng = np.random.default_rng(2731509)
    inputs = shims.sites()["train"]
    rows, labels = [], []
    for i, site in enumerate(inputs):
        by_machine = {
            b: dict(passed=rng.integers(2, size=8).tolist(), work=0.0) for b in shims.choices(site)
        }
        labels.append([by_machine[b] for b in shims.choices(site)])
        rows.append(shim_archive.game_row("train", i, site, labels[-1]))
    return rows, shim_audit.controls(labels, inputs, shims.sites()["test"])


def stub(monkeypatch, rows):
    def training(folder, *, sha256):
        assert sha256 == "0" * 64
        yield from rows

    monkeypatch.setattr(pick.game, "training", training)
    return pick.Lookup(sha256="0" * 64)


def test_all_controls(games, monkeypatch):
    rows, ref = games
    model = stub(monkeypatch, rows)
    assert set(ref) == set(pick.METHODS)
    for i, site in enumerate(shims.sites()["test"]):
        allowed = shims.choices(site)
        point = dict(zip(pick.game.AXES, site.vector, strict=True))
        for k in pick.METHODS:
            selected = model.choose(point, k)
            index = ref[k][i]
            assert selected["mounting"] == pick.game.CODES[index]
            assert selected["games"] == (32 if k == "neighbors" else 1536)
            assert len(selected["neighbors"]) == (32 if k == "neighbors" else 0)
            assert drive_replay.request(selected["request"]) == (allowed[index], site)
            assert pick.installation(selected["request"]) == point


def test_first_maximum_and_stable_distance_ties(games, monkeypatch):
    rows, _ = games
    # The first 32 have equal scores. Put another letter first one record later.
    items = [
        dict(rows[0], id=r["id"], score=[0.25] * 6 if i < 32 else [0.0] * 5 + [1.0])
        for i, r in enumerate(rows)
    ]
    model = stub(monkeypatch, items)
    point = pick.installation(pick.DEMO)
    result = model.choose(point)
    assert result["mounting"] == "A"
    assert [r["id"] for r in result["neighbors"]] == [r["id"] for r in rows[:32]]
    assert model.choose(point, "best")["mounting"] == "F"
    alt = model.choose(dict(point, start=7))
    assert alt["neighbors"] == result["neighbors"]
    assert alt["request"]["installation"]["start"] == 7
    assert alt["request"]["machine"] == result["request"]["machine"]


def test_invalid_conditions(games, monkeypatch):
    model = stub(monkeypatch, games[0])
    point = pick.installation(pick.DEMO)
    for bad in (
        None,
        {},
        dict(pick.DEMO, start=True),
        dict(pick.DEMO, pitch_ps=52.1),
        dict(pick.DEMO, load_pn_nm=float("nan")),
        dict(pick.DEMO, units="nm"),
    ):
        with pytest.raises(ValueError):
            pick.installation(bad)
    answer = model.choose(point)
    request = answer["request"]
    request["normalized"][1] = 0.0
    with pytest.raises(ValueError):
        pick.installation(request)
    with pytest.raises(ValueError):
        model.choose(point, "oracle")
    with pytest.raises(ValueError):
        model.choose(dict(point, extra=0))


def test_cpu_command(tmp_path, monkeypatch, games, capsys):
    stub(monkeypatch, games[0])
    monkeypatch.setattr(pick.guide, "read", lambda: {"editions": {"shims": {"manifest": "0" * 64}}})
    (tmp_path / "shims").mkdir()
    (tmp_path / "shims/manifest.json").touch()
    out = tmp_path / "answer.json"
    opts = ["suggest-shim", "--root", str(tmp_path)]
    new = opts + ["--demo", "--request", str(out), "--json"]
    cli.run(cli.parser().parse_args(new))
    row = json.loads(capsys.readouterr().out)
    assert row["request"] == json.loads(out.read_text())
    cli.run(cli.parser().parse_args(opts + ["--input", str(out)]))
    assert "Mounting " + row["mounting"] in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        cli.run(cli.parser().parse_args(new))
    assert row["request"] == json.loads(out.read_text())


def test_public_rules():
    entry = guide.read()["editions"].get("shims")
    folder = pick.game.DIRECTORY
    if not entry or not all(
        (folder / "data" / kind / split).exists() for kind, split in (*results.TEST, *pick.TABLES)
    ):
        pytest.skip("Fetch the Shims training games and test choices")
    pairs = results.read(Snapshot(folder, sha256=entry["manifest"]))
    policy = pick.Lookup()
    for r, actions in pairs["test"]:
        for rule in pick.METHODS:
            out = policy.choose(r["installation"], rule)
            assert out["mounting"] == actions[rule, None]["symbol"]
            assert out["request"] == pick.game.request(r, out["mounting"])
