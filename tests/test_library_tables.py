from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from atompile import library
from atompile.fetch import atomic_json
from nanollm.synthesis import questions, space


def sample():
    pair = "S8-S16"
    req = space.Request(space.Window(pair, 80, 0, 810, 50), 6, "delivery")
    menu = [None] + [dict(edits=[j, 0], span=80.5, axial=1, registration=j) for j in range(1, 16)]
    archive = {pair: menu}
    programs = library.physical.programs(req.window, archive)
    domain = SimpleNamespace(
        choices=lambda p: (range(16), range(16), range(9), range(7), range(16))
    )
    group = SimpleNamespace(
        request=[req],
        programs=torch.tensor([programs]),
        rewards=torch.arange(16, dtype=torch.float64)[None, :] / 16,
        target=torch.tensor([15]),
    )
    study = SimpleNamespace(
        archive=archive, groups={"supervision": group, "play": group, "validation": group}
    )
    return study, domain, req


def test_prompts_do_not_keep_previous_teacher_target(tmp_path):
    study, domain, req = sample()
    for role in library.ROLES:
        is_train = role == "supervision"
        kwargs = dict(program=tuple(space.CENTER), teacher_utility=-1.0) if is_train else {}
        obs = questions.Observation(role, req, dict(status="unseated"), **kwargs)
        file = tmp_path / (role + ".parquet")
        proof = library.write(file, library.prompts(study, role, [obs], domain), library.PROMPT)
        assert proof["rows"] == 1
        (row,) = pq.read_table(file).to_pylist()
        assert row["programs"][0] == space.program_codes(space.CENTER)
        assert row["target"] == (row["programs"][15] if is_train else None)
        assert row["target_index"] == (15 if is_train else None)
        assert row["target_utility"] == (0.9375 if is_train else None)
        assert row["split"] == library.previous.SPLITS[role]
        if role != "test":
            scores = list(library.scores(study, role))
            assert [s["codes"] for s in scores] == row["programs"]
            assert all(s["chosen_by"] is None for s in scores)
            assert {s["request_id"] for s in scores} == {row["request_id"]}


def test_games_reject_changed_outcomes(tmp_path):
    study, _, _ = sample()
    study.root = tmp_path
    path = tmp_path / "rl/matches/step-0000.json"
    x = 15 / 16
    value = float(np.float32(0.5 + 0.5 * np.tanh(3 * x)))
    rec = dict(
        requests=[0],
        opponent=[-1],
        left=[[0, 15, 14]],
        right=[[15, 0, 14]],
        reward=[[-value, value, 0.0]],
    )
    step = dict(epoch=0, batches=[rec])
    atomic_json(tmp_path / "rl/result.json", dict(updates=1))
    atomic_json(path, step)
    table = tmp_path / "games.parquet"
    assert library.write(table, library.games(study), library.GAME)["rows"] == 3
    rows = pq.read_table(table).to_pylist()
    assert rows[0]["utility"] == rows[1]["rival_utility"] == 0
    assert rows[0]["rival_epoch"] == -1
    assert all(v["split"] == "play" for v in rows)
    rec["reward"][0][0] = 0.0
    atomic_json(path, step)
    with pytest.raises(ValueError, match="margin"):
        list(library.games(study))


def test_coverage_uses_unique_programs():
    report = dict(
        version=library.LIBRARY,
        choice=dict(contests=dict(duels=98304)),
        test=dict(programs=2142, physical=8568),
        familiar=dict(requests=96),
        reversed=dict(requests=32),
    )
    coverage = library.sizes(report)
    assert coverage["library_scores"]["train"] == 6912 * 16
    assert coverage["library_motion"]["train"] == 69336
    assert coverage["library_scores"]["test"] == 2142
    report["test"]["physical"] -= 1
    with pytest.raises(ValueError, match="coverage"):
        library.sizes(report)


def test_portable_games_match_recorded_payoff_and_hold_back_labels(tmp_path):
    from dataclasses import replace

    from atompile.fetch import digest
    from nanollm.library.arena import Arena
    from nanollm.posttrain.arena import duel

    study, domain, req = sample()
    files = {}
    counts = {}
    for role in ("play", "supervision"):
        split = library.previous.SPLITS[role]
        extra = (tuple(space.CENTER), 0.0) if role == "supervision" else ()
        obs = questions.Observation(role, req, dict(status="unseated"), *extra)
        rows = dict(
            library_prompts=library.prompts(study, role, [obs], domain),
            library_scores=library.scores(study, role),
        )
        for name, records in rows.items():
            path = tmp_path / f"{name}-{split}.parquet"
            receipt = library.write(path, records, library.SCHEMAS[name])
            counts.setdefault(name, {})[split] = receipt["rows"]
            files[path.name] = dict(**receipt, config=name, split=split)
    manifest = tmp_path / "manifest.json"
    atomic_json(manifest, dict(version=library.VERSION, counts=counts, files=files))
    train = Arena.open(tmp_path, "train", sha=digest(manifest))
    assert train.teacher(train.observations[0]) == 15
    play = Arena.open(tmp_path)
    (request,) = play.observations
    assert not hasattr(request, "utility")
    assert not hasattr(request, "target")
    (trial,) = play.play(lambda obs: 2, lambda obs: 15)
    assert trial.reward == pytest.approx(duel(2 / 16, 15 / 16))
    assert play.step(request, 15, 2).reward == trial.reward[::-1]
    assert play.step(request, 4, 4).reward == (0.0, 0.0)
    with pytest.raises(ValueError, match="train"):
        play.teacher(request)
    with pytest.raises(ValueError, match="range"):
        play.step(request, 0, 16)
    with pytest.raises(ValueError, match="range"):
        play.utility(replace(request, span=82), 0)
    with pytest.raises(ValueError, match="different|Different"):
        Arena.open(tmp_path, "play", sha="bad")
    path = tmp_path / "library_scores-play.parquet"
    scores = pq.read_table(path).to_pylist()
    obs = pq.read_table(tmp_path / "library_prompts-play.parquet").to_pylist()
    with pytest.raises(ValueError, match="Partial"):
        Arena("play", obs, scores[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        Arena("play", obs, scores + [scores[0]])
    with pytest.raises(ValueError, match="private"):
        Arena("play", [dict(obs[0], target_index=4)], scores)
    with pytest.raises(ValueError, match="missing"):
        Arena.open(tmp_path, "play", powered=True)
    # Keep context and moves fixed while changing the reward source.
    powered = {}
    for key, records in (
        ("prompts", obs),
        ("scores", [dict(x, utility=-x["utility"]) for x in scores]),
    ):
        name = "powered_" + key
        p = tmp_path / f"{name}-play.parquet"
        entry = library.write(p, records, library.SCHEMAS["library_" + key])
        counts[name] = {"play": entry["rows"]}
        powered[p.name] = dict(**entry, config=name, split="play")
    atomic_json(manifest, dict(version="powered-tables-v1", counts=counts, files=powered))
    changed = Arena.open(tmp_path, "play", powered=True)
    assert changed.observations == play.observations
    assert changed.step(request, 2, 15).reward == pytest.approx(trial.reward[::-1])
    atomic_json(manifest, dict(version=library.VERSION, counts=counts, files=files))
    with path.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="Modified"):
        Arena.open(tmp_path)


def test_structured_control_uses_only_matched_training_windows():
    from dataclasses import replace
    from pathlib import Path

    from nanollm.library.arena import Observation
    from nanollm.library.neighbors import Nearest

    cfg = library.physical.read(Path("configs/library-neighbors.json"))
    center = Observation("t", "w", "S8-S16", 80, 1, 810, 42, 6, "delivery", "test", ())
    obs = [replace(center, request_id=f"plus{i}") for i in range(8)]
    obs.extend(replace(center, request_id=f"minus{i}", axial=-1) for i in range(8))
    obs.extend(replace(center, request_id=f"other{i}", support=10) for i in range(8))
    train = SimpleNamespace(
        split="train",
        observations=obs,
        utility=lambda r, i: int(i == (1 if r.axial < 0 else (2 if r.support == 6 else 3))),
    )
    policy = Nearest(train, cfg)
    assert policy(center) == 2
    assert policy(replace(center, pair="S16-S8")) == 1
    assert policy(replace(center, support=10)) == 3
    assert policy(replace(center, axial=0)) == 1
    with pytest.raises(ValueError, match="Insufficient"):
        policy(replace(center, load=-810))
    train.split = "test"
    with pytest.raises(ValueError, match="supervision"):
        Nearest(train, cfg)
