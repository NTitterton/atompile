"""Verify simultaneous choices, leakage boundaries and a fresh CPU challenge."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from pettingzoo.test import parallel_api_test, parallel_seed_test

from atompile import drive_choices as choices
from nanollm.rival import game
from nanollm.workshop import drive_duel as duel
from nanollm.workshop import drive_replay
from nanollm.workshop import tooth_rows as rows
from nanollm.workshop.drive_duel import DESIGNER as D
from nanollm.workshop.drive_duel import TESTER as T

CURRENT = dict(s8_mask=0, h16_mask=963, span=81.5, axial=-5.75, clock=5)
ALT = dict(CURRENT, s8_mask=64)


def sample(n, m, inverse):
    codes = [choices.compact(dict(CURRENT, clock=5 + i)) for i in range(n)]
    sites = {i: asdict(s) for i, s in enumerate(game.draw(902, count=m))}
    settings = [choices.condition(s, game.settings()) for s in sites.values()]
    question = choices.prompt(codes[0], codes, settings)
    starts = {}
    for i, code in enumerate(codes):
        starts[code] = []
        for j in sites:
            p = (2 * i + j) % 9
            if inverse:
                p = 8 - p
            starts[code].append((min(p, 4), max(0, p - 4), p + 8 * (p == 8)))
    return question, dict(
        id=hashlib.sha256(question.encode()).hexdigest(),
        hold=codes[0],
        installations=sites,
        starts=starts,
    )


@pytest.fixture
def fake(monkeypatch):
    def make(n=3, m=4, inverse=False):
        question, row = sample(n, m, inverse)
        monkeypatch.setattr(choices, "training", lambda *a: (None, game.settings(), ""))
        monkeypatch.setattr(choices, "examples", lambda *a: iter([(question, row)]))
        return duel.DriveDuel()

    return make


def test_parallel_api_and_seed(fake):
    parallel_api_test(fake(), num_cycles=20)
    # The seed test samples unmasked actions, so run it on a full menu.
    parallel_seed_test(lambda: fake(6, 8), num_cycles=20)


def test_score_is_hidden_until_both_players_act(fake):
    a, b = fake(), fake(inverse=True)
    left, info = a.reset(seed=17)
    right, other = b.reset(seed=17)
    assert info == other and "prompt" not in info[T]
    for k in (D, T):
        assert a.observation_space(k).contains(left[k])
        for name in left[k]:
            np.testing.assert_array_equal(left[k][name], right[k][name])
    np.testing.assert_array_equal(left[D]["action_mask"], [1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(left[T]["action_mask"], [1, 1, 1, 1, 0, 0, 0, 0])
    i = info[D]["current"]
    assert left[D]["machines"][i, 1] == 1
    before = left[T]["machines"].copy()
    left[D]["machines"].fill(0)
    np.testing.assert_array_equal(left[T]["machines"], before)
    left[T]["action_mask"].fill(1)
    info[D]["current"] = 5
    with pytest.raises(ValueError):
        a.step({D: i, T: 7})
    actions = {D: np.int64(i), T: 0}
    assert a.step(actions)[1][D] == 0
    assert b.step(actions)[1][D] == 1
    with pytest.raises(RuntimeError):
        b.step(actions)


def test_every_legal_choice_uses_matching_program_and_site(fake):
    question, row = sample(3, 4, False)
    g = fake()
    assert g.ids == (row["id"],)
    scores = {}
    for i, code in enumerate(question.split("\nOptions\n")[1].splitlines()):
        for j, (speed, torque, grade) in enumerate(row["starts"][code]):
            obs, info = g.reset(options={"id": row["id"]})
            assert info[D]["prompt"] == question and info[D]["machines"][i] == code
            s = game.Installation(**row["installations"][j])
            np.testing.assert_allclose(obs[T]["installations"][j, 2:], s.vector[1:])
            final, rewards, done, truncated, result = g.step({D: i, T: j})
            assert done == {D: True, T: True} and not any(truncated.values()) and not g.agents
            assert all(not obs["action_mask"].any() for obs in final.values())
            assert rewards == {D: grade / 16, T: -grade / 16}
            assert (
                result[D] == result[T]
                and result[D]["speed_passed"] == speed
                and result[D]["torque_passed"] == torque
            )
            design, stress = drive_replay.request(result[D]["request"])
            assert design == rows.Design(*json.loads(code).values()) and stress == s
            result[D]["request"]["machine"]["clock"] = 99
            assert result[T]["request"]["machine"] == json.loads(code)
            scores[i, j] = rewards[D]
    assert max(scores.values()) <= 1 and min(scores.values()) == 0


@pytest.mark.parametrize(
    "actions",
    [
        {},
        {D: 0},
        {D: 0, T: 0, "other": 0},
        {D: 3, T: 0},
        {D: 1, T: True},
        {D: -1, T: 1},
        {D: 1, T: np.bool_(True)},
        {D: 0.0, T: 0},
        {D: 0, T: 4},
    ],
)
def test_reject_illegal_unilateral_or_padded_actions(fake, actions):
    g = fake()
    g.reset()
    with pytest.raises(ValueError):
        g.step(actions)
    assert g.agents == [D, T]
    g.step({D: 0, T: 0})


def test_disallow_non_training_requests(fake):
    g = fake()
    for opts in ({"split": "test"}, {"id": "absent"}, 1):
        with pytest.raises(ValueError):
            g.reset(options=opts)
        assert not g.agents


def test_fresh_case_uses_the_same_physics_and_both_directions(monkeypatch):
    seen = []
    launch = rows.launch

    def track(design, case, mode, drive, **kwargs):
        row = launch(design, case, mode, drive, **kwargs)
        seen.append((design, case, mode, drive, row))
        return row

    monkeypatch.setattr(rows, "launch", track)
    g = duel.LiveDriveDuel([CURRENT, ALT])
    try:
        obs, info = g.reset(seed=17)
        assert not seen and info[D] == g.reset(seed=17)[1][D]
        assert g.observation_space(D).contains(obs[D])
        i = info[D]["current"]
        _, pay, _, _, result = g.step({D: i, T: 2})
        design, stress = drive_replay.request(result[D]["request"])
        assert design.vector == list(CURRENT.values()) and len(seen) == 8
        pair = {d: [] for d in rows.DRIVES}
        for b, case, spec, d, r in seen:
            assert b == design and spec == {"dt": 0.02, "pitches": 16}
            assert case == stress.trials()[len(pair[d])]
            pair[d].append(r)
        assert rows.score(pair)[0] == pay[D] == -pay[T]
        assert info[D] != g.reset()[1][D]
        with pytest.raises(ValueError):
            g.reset(options={"id": "training"})
    finally:
        g.close()
    with pytest.raises(ValueError):
        g.reset()


@pytest.mark.parametrize(
    "machines,kw",
    [
        ([CURRENT], {}),
        ([CURRENT, CURRENT], {}),
        ([CURRENT, dict(ALT, clock=False)], {}),
        ([CURRENT, dict(ALT, h16_mask=1024)], {}),
        ([CURRENT, dict(ALT, rank=1)], {}),
        ([CURRENT, ALT], {"sites": 5}),
        ([CURRENT, ALT], {"workers": 0}),
        ([CURRENT, ALT], {"workers": True}),
    ],
)
def test_reject_invalid_live_menus(machines, kw):
    with pytest.raises(ValueError):
        duel.LiveDriveDuel(machines, **kw)


def test_training_data_and_reward_match_public_export():
    source = Path("artifacts/experiments/two-drives")
    if (
        not (source / "manifest.json").exists()
        or "two-drives" not in choices.guide.read()["editions"]
    ):
        pytest.skip("Requires the published Two Drives training tables")
    env = duel.DriveDuel(source)
    db, cfg, _ = choices.training(source)
    for q, row in choices.examples(db, cfg):
        obs, info = env.reset(options={"id": row["id"]})
        assert info[D]["prompt"] == q
        count = int(obs[T]["action_mask"].sum())
        for i, code in enumerate(info[D]["machines"]):
            total = 0.0
            for j in range(count):
                env.reset(options={"id": row["id"]})
                _, pay, _, _, data = env.step({D: i, T: j})
                a, b, v = row["starts"][code][j]
                assert data[D]["speed_passed"] == a and data[D]["torque_passed"] == b
                assert pay[D] == v / 16 == -pay[T]
                total += pay[D]
            assert total / count == row["scores"][code]
