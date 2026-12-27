"""Check the assembled policy interface without consulting held-out physical results."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import joint, joint_command, turn_state
from nanollm.gears import joint_agent as ja
from nanollm.gears import joint_live as live
from nanollm.gears import joint_motion as jm
from nanollm.gears import joint_picker as jp


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(89)
    ws = {
        role: [
            {k: rng.normal(0, 0.07, size=sh).astype("f4") for k, sh in jp.dimensions(role).items()}
            for _ in jp.SEEDS
        ]
        for role in jp.RULES
    }
    normal = (np.zeros(jp.HIDDEN, np.float32), np.ones(1, np.float32))
    fit = jp.Players.stack("matched", normal, ws)
    bank = jm.Bank(np.repeat(jm.fast_command.grid().data[jm.PAIR_INDEX][None], 15, axis=0))
    return ja.Agent(bank, fit, 11, "example-weights", "example-table")


@pytest.fixture(scope="module")
def preview(model):
    return model.decisions(index=3)


def test_observation_and_fresh_state(tmp_path, model, preview):
    local = tmp_path / "observation.safetensors"
    ix = next(i for i, r in enumerate(jm.turn_exam.questions(), 1) if r["id"] == preview["id"])
    turn_state.export(local, ix)
    item = model.decisions(state=local)
    assert item["index"] is None
    for key in ("prompt", "menu", "selected", "searches", "stress", "details", "model"):
        assert item[key] == preview[key]
    assert all(
        not set(row).intersection({"admissible", "credit", "measured"}) for row in preview["menu"]
    )
    for bad in [None, 0, 321, True]:
        with pytest.raises(ValueError):
            ja.observation(index=bad)
    with pytest.raises(ValueError):
        ja.observation(index=3, state=local)


def test_decisions_match_menu(preview):
    legal = joint.LIBRARIES["matched"]
    assert [r["program"] for r in preview["menu"]] == list(legal)
    for role in ja.POLICIES:
        choice = ja.selection(preview, role)
        assert choice["program"] in legal
        assert choice["code"] in jm.ta.CODES
        if role in jp.RULES:
            p = [r["probabilities"][role] for r in preview["menu"]]
            assert sum(p) == pytest.approx(1)
            assert choice["program"] == legal[np.argmax(np.round(p, 10))]
        assert choice["atoms"] == choice["driver"]["sites"] + choice["follower"]["sites"]
        estimate = choice["cases"]
        assert tuple(estimate) == jm.ta.CASES
        credit = [r["credit"] for r in estimate.values()]
        assert choice["estimated_score"] == pytest.approx(0.5 * (np.mean(credit) + min(credit)))
    assert ja.selection(preview, "fixed")["program"] == 11
    assert ja.selection(preview, "first_edit")["program"] == 8
    assert ja.selection(preview, "search_intact")["program"] == 0
    assert sum(preview["stress"]["tester"].values()) == pytest.approx(1)
    bad = deepcopy(preview)
    bad["selected"]["league"]["code"] = "999"
    with pytest.raises(ValueError):
        ja.selection(bad, "league")


def test_installation_and_manual_controls(tmp_path, preview):
    left, right = live.challengers(preview, "supervised", "intact", (1, "230"))
    assert left == dict(role="supervised", **preview["selected"]["supervised"])
    assert right == dict(role="manual", program=1, code="230")
    assert live.locate(1, "230") == "01-230"
    assert live.settings(preview, None) != live.settings(preview, 0) == live.settings(preview, 0)
    assert live.settings(preview, 0) != live.settings(preview, 1)
    for v in (False, -1, 2**32):
        with pytest.raises(ValueError):
            live.settings(preview, v)
    for v in ((15, "000"), (True, "311"), (1, "003")):
        with pytest.raises(ValueError):
            live.challengers(preview, "direct", "intact", v)
    with pytest.raises(FileExistsError):
        live.simulate(tmp_path, preview)
    with pytest.raises(ValueError):
        live.simulate(tmp_path / "out", preview, workers=11)


def test_command_retains_source(model, preview, monkeypatch, tmp_path, capsys):
    parser = argparse.ArgumentParser()
    joint_command.configure(parser)
    out = tmp_path / "design.json"
    args = parser.parse_args(
        [
            "choose",
            "--index",
            "3",
            "--library",
            "matched",
            "--policy",
            "first_edit",
            "--json",
            "--out",
            str(out),
        ]
    )
    monkeypatch.setattr(ja.Agent, "open", lambda **_: model)
    joint_command.run(args)
    doc = json.loads(capsys.readouterr().out)
    assert doc == json.loads(out.read_bytes())
    assert doc["choice"] == ja.selection(preview, "first_edit")
    assert doc["id"] == preview["id"]
    with pytest.raises(FileExistsError):
        joint_command.run(args)


def test_private_build_contains_both_gears(tmp_path, monkeypatch):
    def mock(work):
        assert work == tmp_path

    monkeypatch.setattr(live.demo, "kernels", mock)
    live.stage(tmp_path)
    assert (tmp_path / joint.MENU).read_bytes() == Path(joint.MENU).read_bytes()
    assert (tmp_path / joint.CONFIG).read_bytes() == Path(joint.CONFIG).read_bytes()
    assert all((tmp_path / "examples" / "drive" / (r + ".mmp.gz")).exists() for r in joint.KEYS)


def test_sealed_agent_matches_committed_decisions():
    lock = json.loads(Path("reports/joint-lock.json").read_bytes())
    index = {q["id"]: i + 1 for i, q in enumerate(jm.questions()[0])}
    held = lock["rows"][0]
    for name in joint.LIBRARIES:
        player = ja.Agent.open(library=name)
        doc = player.decisions(index=index[held["id"]])
        for rule, expected in held[name].items():
            assert ja.selection(doc, rule)["program"] == expected


def test_cached_player_fetch(tmp_path, monkeypatch):
    from shutil import copyfile

    from nanollm.gears import joint_assets as assets

    root = tmp_path / "wheel"
    root.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "storage"))
    requests = []

    def fake(k, path):
        requests.append(k)
        copyfile(Path(k), path)

    monkeypatch.setattr(assets, "_download", fake)
    with pytest.raises(FileNotFoundError, match="joint fetch"):
        assets.obtain(root, verify=True)
    assert not requests
    paths = assets.obtain(root, table_only=True)
    assert list(paths) == requests == [assets.TABLE]
    all_paths = assets.obtain(root)
    assert list(assets.FILES) == requests
    assert all_paths == assets.obtain(root, verify=True) == assets.obtain(root)
    assert list(assets.FILES) == requests
    assert assets.locate(Path("."), assets.TABLE) == Path(assets.TABLE)
    from nanollm.gears import turn_live

    for path in (joint.CONFIG, turn_live.RECIPES, joint.MENU):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        copyfile(path, root / path)
    monkeypatch.setattr(jm, "ROOT", root)
    loaded = ja.Agent.open(library="matched")
    assert loaded.model_sha == assets.PLAYERS["matched"]["sha256"]
    assert loaded.table_sha == assets.ESTIMATES
    paths[assets.TABLE].write_bytes(b"bad")
    with pytest.raises(ValueError, match="Wrong size"):
        assets.obtain(root)
    assert paths[assets.TABLE].read_bytes() == b"bad"


def test_corrupt_download_keeps_cache_clean(tmp_path, monkeypatch):
    from nanollm.gears import joint_assets as assets

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(assets, "_download", lambda k, p: p.write_bytes(b"bad"))
    with pytest.raises(ValueError, match="Wrong size"):
        assets.obtain(tmp_path)
    assert not (assets.cache() / assets.TABLE).exists()
    with pytest.raises(ValueError):
        assets.locate(tmp_path, "../wrong")
    path = tmp_path / assets.TABLE
    path.parent.mkdir(exist_ok=True, parents=True)
    path.symlink_to(Path(assets.TABLE).resolve())
    with pytest.raises(FileNotFoundError):
        assets.obtain(tmp_path, table_only=True)
