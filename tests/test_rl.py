"""Exercise the standard interfaces without a backbone or a full data build."""

import json
import runpy

import numpy as np
import pytest

from nanollm import drive_game
from nanollm.library import arena

rl = pytest.importorskip("nanollm.rl", exc_type=ModuleNotFoundError)


def arena_fixture():
    programs = [[f"{k:03d}", "100", "204", "303", "400"] for k in range(16)]
    menus = [sorted(set(column)) for column in zip(*programs, strict=True)]
    context = dict(
        request_id="test request",
        window_id="window",
        pair="S8-S16",
        center_distance_angstrom=80.0,
        center_axial_angstrom=0.0,
        load_pn_nm=810,
        pitch_ps=50,
        support_nn=6,
        goal="delivery",
        split="play",
        prompt="Design an 80 Å transmission.",
        programs=programs,
        legal_codes=menus,
    )
    scores = [
        dict(
            request_id=context["request_id"],
            window_id="window",
            pair="S8-S16",
            split="play",
            in_library=True,
            candidate=k,
            codes=p,
            utility=k / 16,
        )
        for k, p in enumerate(programs)
    ]
    return arena.Arena("play", [context], scores)


def test_full_menu_audit():
    checks = runpy.run_path("scripts/check_rl.py")
    data = arena_fixture()
    assert checks["check_library"](data)["matches"] == 16
    assert checks["check_library"](data, all_pairs=True)["matches"] == 256
    (obs,) = data.observations
    motions = [
        dict(
            request_id=obs.request_id,
            candidate=i,
            challenge=j,
            refined=False,
            codes=list(program),
            credit=i / 16,
            load_work_ev=i if i else 1,
            ideal_work_ev=16,
            admissible=i > 0,
        )
        for i, program in enumerate(obs.programs)
        for j in range(4)
    ]
    work = checks["check_work"]
    work(data, [*motions, dict(motions[0], refined=True, credit=0.7)])
    with pytest.raises(ValueError, match="Repeated"):
        work(data, [*motions, motions[-1]])
    with pytest.raises(ValueError, match="Missing"):
        work(data, motions[1:])
    for value in (float("nan"), 0.5):
        with pytest.raises(ValueError, match="work"):
            work(data, [*motions[:-1], dict(motions[-1], load_work_ev=value)])
    with pytest.raises(ValueError, match="game utility"):
        work(data, [*motions[:-1], dict(motions[-1], load_work_ev=20, credit=1.0)])


@pytest.mark.parametrize("builder", [rl.Duel.drive, lambda: rl.Duel(arena_fixture())])
def test_standard_protocols(builder):
    from gymnasium.utils.env_checker import check_env
    from pettingzoo.test import parallel_api_test, parallel_seed_test

    parallel_api_test(builder(), num_cycles=32)
    parallel_seed_test(builder)
    check_env(rl.Against(builder()), skip_render_check=True)


@pytest.mark.parametrize("budget", [1, 3, 5])
def test_measured_requests_match_on_every_move(budget):
    records = drive_game.load()["play"]
    duel = rl.Duel(records, budget=budget)
    source = drive_game.DriveDuel(budget=budget)
    for i, r in enumerate(records):
        expected = source.reset(r)
        views, info = duel.reset(options={"index": i})
        assert set(info["left"]) == {"request_id"}
        assert views["left"]["codes"].shape == (75, 1)
        for turn in range(budget):
            chosen = {}
            for side, v in zip(rl.PLAYERS, expected, strict=True):
                obs = views[side]
                assert set(obs) == {"action_mask", "remaining", "codes", "observation"}
                assert duel.observation_space(side).contains(obs)
                assert rl.text(obs) == v.prompt
                assert obs["remaining"] == budget - turn
                legal = np.flatnonzero(obs["action_mask"])
                assert tuple(rl.codes(obs, a)[0] for a in legal) == v.legal
                chosen[side] = legal[0 if side == "left" else -1]
            expected, payoff, done = source.step(*(drive_game.ACTIONS[k] for k in chosen.values()))
            views, scores, terminated, cut, info = duel.step(chosen)
            assert tuple(scores.values()) == payoff and not any(cut.values())
            assert list(terminated.values()) == [done, done]
            assert bool(duel.agents) != done
            for side, v in zip(rl.PLAYERS, expected, strict=True):
                assert info[side]["utility"] == v.best.robust
                assert info[side]["last"] == v.history[-1].line
                assert rl.text(views[side]) == v.prompt
                assert not views[side]["action_mask"][chosen[side]]
        with pytest.raises(RuntimeError):
            duel.step(chosen)


def test_independent_masks_and_rejection_before_moves():
    duel = rl.Duel.drive(budget=3)
    a, b = rl.PLAYERS
    start, info = duel.reset(seed=8)
    start[a]["codes"].fill(77)
    start[a]["action_mask"].fill(0)
    start[a]["observation"].fill(32)
    info[a]["request_id"] = "modified"
    assert rl.codes(start[b], 0) == ("000",)
    assert start[b]["action_mask"].sum() == 75
    for invalid in ({a: 0}, {a: 0, b: 75}, {a: True, b: 0}, {a: 0, b: 1.0}, {a: -1, b: 0}):
        with pytest.raises(ValueError):
            duel.step(invalid)
    views, _, _, _, ids = duel.step({a: 0, b: 1})
    assert ids[a]["request_id"] == info[b]["request_id"]
    assert views[a]["action_mask"][1] and views[b]["action_mask"][0]
    assert rl.codes(views[a], 0) == ("000",)
    assert rl.text(views[a]).startswith(rl.text(start[b]))
    with pytest.raises(ValueError, match="Repeated"):
        duel.step({a: 1, b: 1})
    views, *_ = duel.step({a: 1, b: 0})
    assert views[a]["remaining"] == 1
    assert not views[b]["action_mask"][:2].any()


def test_gym_opponent_never_sees_other_attempts_or_proposals():
    rivals = []

    def opponent(obs, rng):
        rivals.append(rl.text(obs))
        return np.flatnonzero(obs["action_mask"])[-1]

    env = rl.Against(rl.Duel.drive(budget=2), opponent)
    view, info = env.reset(seed=4)
    assert env.action_masks().all()
    env.action_masks().fill(False)
    played, score, done, _, result = env.step(0)
    assert score == 0 and not done
    assert env.action_masks().sum() == 74 and not env.action_masks()[0]
    assert result["last"] in rl.text(played)
    with pytest.raises(ValueError):
        env.step(0)
    out, _, done, _, _ = env.step(1)
    assert done and len(rivals) == 2
    assert not out["action_mask"].any()
    assert rivals[0] == rl.text(view) and result["last"] not in rivals[1]
    assert info == dict(request_id=result["request_id"])


def test_library_outcome_and_menu():
    data = arena_fixture()
    duel = rl.Duel(data)
    (request,) = data.observations
    start, info = duel.reset()
    assert set(info["left"]) == {"request_id"}
    assert rl.text(start["left"]) == request.prompt
    assert rl.codes(start["left"], 9) == request.programs[9]
    final, rewards, term, trunc, info = duel.step(dict(left=15, right=2))
    assert all(term.values()) and not any(trunc.values())
    assert tuple(rewards.values()) == data.step(request, 15, 2).reward
    assert info["right"]["utility"] == 2 / 16
    assert not rl.text(final["left"]) and not final["right"]["action_mask"].any()
    assert duel.observation_space("left").contains(final["left"])


def test_installed_game_does_not_trust_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    drive_game.PREVIEW.parent.mkdir(parents=True)
    drive_game.PREVIEW.write_bytes(b"untrusted")
    assert rl.Duel.drive().size == 40
    assert rl.Duel.drive(split="test").size == 72
    with pytest.raises(ValueError, match="hash"):
        rl.Duel.drive(sha256="wrong")
    with pytest.raises(ValueError, match="hash"):
        rl.Duel.drive(drive_game.PREVIEW, sha256=arena.sha256(rl.DRIVE_PREVIEW))

    receipt = tmp_path / "examples/drive/preview.json.gz.receipt.json"
    receipt.write_text(json.dumps({"sha256": arena.sha256(rl.DRIVE_PREVIEW)}))
    monkeypatch.setattr(rl, "DRIVE_PREVIEW", drive_game.PREVIEW)
    with pytest.raises(ValueError, match="hash"):
        rl.Duel.drive()


def test_source_receipt_and_split(tmp_path):
    payload = drive_game.PREVIEW
    sha = arena.sha256(payload)
    assert rl.Duel.drive(payload, sha256=sha).size == 40
    path = "environment/drive.json.gz"
    (tmp_path / "environment").mkdir()
    (tmp_path / path).write_bytes(payload.read_bytes())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": {path: {"sha256": sha}}}))
    assert rl.Duel.drive(tmp_path, sha256=arena.sha256(manifest)).size == 40
    with pytest.raises(ValueError, match="manifest"):
        rl.Duel.drive(tmp_path, sha256="wrong")
    (tmp_path / path).write_bytes(b"x")
    with pytest.raises(ValueError, match="hash"):
        rl.Duel.drive(tmp_path)
    data = drive_game.load()
    with pytest.raises(ValueError, match="mix"):
        rl.Duel([data["play"][0], data["test"][0]])
    with pytest.raises(ValueError):
        rl.Duel.drive(split="validation and test")
    with pytest.raises(ValueError, match="truncation"):
        rl._view("Å" * rl.WIDTH, np.array([1]), np.array([1]), 1)


def test_batched_gym_observations_can_drive_three_distinct_matches():
    from gymnasium.vector import SyncVectorEnv

    # Decode the drive table once, with one cursor and rival RNG per environment.
    games = drive_game.load()["play"]
    env = SyncVectorEnv([lambda: rl.Against(rl.Duel(games)) for _ in range(3)])
    previous = None
    try:
        for _ in range(2):
            obs, info = env.reset(seed=78)
            assert obs["codes"].shape == (3, 75, 1)
            assert len(set(info["request_id"])) == 3
            for i in range(5):
                assert (obs["action_mask"].sum(axis=1) == 75 - i).all()
                obs, rewards, done, cut, info = env.step(obs["action_mask"].argmax(axis=1))
                assert not cut.any() and (done == (i == 4)).all()
                if i != 4:
                    assert not rewards.any()
            assert (obs["remaining"] == 0).all()
            if previous is not None:
                np.testing.assert_array_equal(rewards, previous)
            previous = rewards.copy()
    finally:
        env.close()
