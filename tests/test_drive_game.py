"""Check the compact measured environment without relying on a separate dataset or a GPU."""

import json
import math
import random
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from atompile.fetch import digest
from nanollm import drive_game as game
from nanollm.posttrain.arena import duel
from nanollm.revision import episode


@pytest.fixture(scope="module")
def data():
    path = game.PREVIEW
    info = json.loads(path.with_name(path.name + ".receipt.json").read_bytes())
    assert info["requests"] == 168
    assert info["simulator"]["arena"] == digest(Path(game.__file__))
    assert info["simulator"]["feedback"] == digest(Path(episode.__file__))
    assert info["simulator"]["export"] == digest(Path("scripts/drive_export.py"))
    return game.load(path, sha256=info["sha256"])


def test_data_and_prompt_equivalence(data):
    assert {k: len(v) for k, v in data.items()} == dict(train=40, play=40, validation=16, test=72)
    assert len({r.id for rows in data.values() for r in rows}) == 168
    with pytest.raises(ValueError, match="hash"):
        game.load(sha256="invalid")
    d = game.DriveDuel()
    moves = random.Random(44)
    for rows in data.values():
        for row in rows:
            a, b = d.reset(row)
            assert a == b and a.prompt == row.prompt
            for turn in range(1, 6):
                (a, b), pay, done = d.step(a.sample(moves), b.sample(moves))
                assert done == (turn == 5)
                for view in (a, b):
                    assert len(view.history) == turn
                    assert view.remaining == 5 - turn
                    assert len(view.legal) == (0 if done else 75 - turn)
                    if not done:
                        entries = [vars(v) for v in view.history]
                        assert view.prompt == episode.prompt(row.prompt, entries, True)
                expected = duel(a.best.robust, b.best.robust) if done else (0.0, 0.0)
                assert pay == pytest.approx(expected)


def test_invalid_pair_has_no_side_effects(data):
    d = game.DriveDuel(3)
    with pytest.raises(RuntimeError):
        d.step("000", "000")
    with pytest.raises(ValueError):
        d.reset(data["train"][0], share_opening="0000")
    a, b = d.reset(data["train"][0], share_opening="220")
    assert len(a.history) == 1 and "220" not in b.legal
    with pytest.raises(FrozenInstanceError):
        a.history[0].robust = 123
    with pytest.raises(ValueError):
        d.step("001", "220")
    (a, b), _, done = d.step("001", "010")
    assert a.history[1].code == "001" and b.history[1].code == "010"
    assert b.history[1].line not in a.prompt and a.history[1].line not in b.prompt
    assert not done
    (a, b), rewards, done = d.step("010", "001")
    assert done and a.done and b.done and rewards == (0, 0)
    with pytest.raises(RuntimeError):
        d.step("020", "020")


def test_frozen_opponents(data):
    preview = json.loads(game.POLICIES.read_bytes())
    assert preview["preview"] == digest(game.PREVIEW)
    for k in game.MODELS:
        policy = game.recorded(k)
        with pytest.raises(ValueError):
            policy(game.DriveDuel().reset(data["train"][0])[0])
    for budget, wanted in ((1, (13, 9)), (5, (14, 15))):
        result = game.compare(
            data["test"], game.recorded("self_play"), game.recorded("supervised"), budget=budget
        )
        assert len(result) == 72
        assert tuple(sum(r[k].passed == 36 for r in result) for k in ("left", "right")) == wanted
        flipped = game.compare(
            data["test"], game.recorded("supervised"), game.recorded("self_play"), budget=budget
        )
        assert all(
            math.isclose(x["reward"], -y["reward"]) for x, y in zip(result, flipped, strict=True)
        )
    row = data["test"][0]
    d = game.DriveDuel()
    picked = game.recorded("self_play")
    code = picked(d.reset(row)[0])
    wrong = next(a for a in game.ACTIONS if a != code)
    with pytest.raises(ValueError, match="history"):
        picked(d.reset(row, share_opening=wrong)[0])


def test_directly_executable_from_an_isolated_python():
    result = subprocess.run(
        [
            sys.executable,
            "-IS",
            game.__file__,
            "--split",
            "test",
            "--left",
            "self_play",
            "--right",
            "editor",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert "passed 14 of 72" in result.stdout


def test_offline_inspector_matches_all_deployment_choices(data):
    import base64

    page = Path("examples/drive/lab.html").read_text()
    payload = json.loads(page.split('id="results">', 1)[1].split("</script>", 1)[0])
    policies = json.loads(game.POLICIES.read_bytes())
    assert payload["panel"] == policies["source"]
    assert payload["preview"] == policies["preview"]
    assert payload["menu"] == list(game.ACTIONS)
    assert all(
        len(base64.b64decode(rotor["xyz"], validate=True)) == 6 * rotor["sites"]
        for rotor in payload["rotors"].values()
    )
    kinds = set()
    for row, record in zip(payload["items"], data["test"], strict=True):
        assert row["moves"] == policies["proposals"][record.id]
        assert row["id"] == record.id
        assert row["mesh"] == record.mesh
        assert len(row["span"]) == len(row["axial"]) == 5
        for measures, trial in zip(row["actions"], record.table, strict=True):
            assert measures[0] == trial.robust and measures[1] == round(trial.nominal, 4)
            codes = measures[6]
            kinds.update(codes)
            assert len(codes) == 36 and 0 <= measures[7] < 36
            assert codes.count("P") == trial.passed
            assert (codes[payload["center"]] == "P") == trial.nominal_pass
    assert kinds <= {*"PSCUBNWFTGM"}
