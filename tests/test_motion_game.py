import numpy as np
import pytest

from nanollm.gears.kinetic import SHAPE, Motions, assess
from nanollm.posttrain.arena import GEAR_ACTIONS
from nanollm.posttrain.moving_arena import CENTER, MovingBrief, draw


def toy(**edits):
    fields = {
        "state": 0,
        "completion": 1.0,
        "ratio_fraction": 1.0,
        "delivery_fraction": 0.92,
        "energy_error_fraction": 0.0001,
        "peak_phase_teeth": 0.16,
        "phase_std_teeth": 0.04,
        "min_r_over_sigma": 0.75,
        "peak_reaction_nn": 3.4,
        **edits,
    }
    return Motions("P6-P6", {k: np.full(SHAPE, v) for k, v in fields.items()})


def test_timing_and_load_lanes():
    i = np.arange(np.prod(SHAPE)).reshape(SHAPE)
    table = Motions("P6-P6", {"index": i})
    for load in (-360, 360, 810, -810):
        for pitch in (18, 54):
            brief = MovingBrief("P6-P6", 3, 3, 1, 2, load, pitch, 10, "delivery")
            points = brief.points
            row = table.stress(points, load, pitch)["index"]
            assert row.shape == (75, 36)
            for j in (0, 14, 33, 48, 74):
                assert row[j, CENTER] == table.nominal(points[j], load, pitch)["index"]
                k, x, y, lane, d = np.unravel_index(row[j], SHAPE)
                assert np.unique(k).tolist() == [points[j, 2]]
                assert np.unique(x).tolist() == (points[j, 0] + np.arange(-1, 2)).tolist()
                assert np.unique(y).tolist() == (points[j, 1] + np.arange(-1, 2)).tolist()
                assert np.unique(d).tolist() == [0, 1]
                assert (
                    np.unique(lane).tolist()
                    == {
                        -360: [0, 1],
                        360: [3, 4],
                        810: [4, 5],
                        -810: [1, 2],
                    }[load]
                )
                assert len(np.unique(row[j])) == 36
    with pytest.raises(ValueError):
        table.stress([(0, 1, 0)], 360, 18)


def test_motion_failures_and_limits():
    a = toy()
    inputs = a.values
    for field in inputs.values():
        field.flat[:9] = field.flat[0]
    inputs["state"].flat[0:2] = [1, 2]
    inputs["completion"].flat[:2] = [0.6, 0.1]
    inputs["min_r_over_sigma"].flat[2] = 0.64
    inputs["energy_error_fraction"].flat[3] = 0.03
    inputs["delivery_fraction"].flat[4:7] = [1.0, 1.00005, 1.05]
    inputs["delivery_fraction"].flat[7] = np.nan
    inputs["peak_reaction_nn"].flat[8] = 12
    score, ok, reliable = assess(inputs, 10, "delivery")
    assert np.isfinite(score).all()
    assert score.flat[1] < score.flat[0] < score.flat[3] < score.flat[2] < score.flat[4]
    assert score.flat[4] == score.flat[5]
    assert reliable.ravel()[:9].tolist() == [
        False,
        False,
        True,
        False,
        True,
        True,
        False,
        False,
        True,
    ]
    assert ok.ravel()[:9].tolist() == [False, False, False, False, True, True, False, False, False]
    assert not (score[~ok] >= 0).any()
    assert (score[ok] > 0).all()


def test_disjoint_moving_prompts_and_duels():
    left = set(draw("P6-P6", "train", 256, "sample"))
    right = set(draw("P6-P6", "play", 256, "sample"))
    assert len(left) == len(right) == 256
    assert not left & right
    brief = next(iter(left))
    table = toy()
    i, j, k = brief.point("000")
    table.values["peak_reaction_nn"][k, i, j] = 200
    game = brief.payoffs(table)
    assert game.actions == GEAR_ACTIONS
    assert game.teacher != "000"
    loss, gain = game.play("000", "220")
    assert loss == -gain and loss < 0
    with pytest.raises(ValueError, match="split"):
        next(draw("S16-S32", "play", 5, "test"))


def test_support_runner_remeasures_proposals_before_loading_traces(monkeypatch):
    import runpy
    from dataclasses import asdict
    from types import SimpleNamespace

    from nanollm.posttrain import moving_arena
    from nanollm.search.env import Episode

    validate = runpy.run_path("scripts/beam_supports.py")["validate"]
    rotor = SimpleNamespace(teeth=6, radius=28)
    grid = SimpleNamespace(
        mesh=SimpleNamespace(driver=rotor, follower=rotor), span=np.arange(25.0) + 60
    )
    motions = toy()
    monkeypatch.setattr(moving_arena, "recorded", lambda mesh: motions)
    monkeypatch.setattr(moving_arena, "grid_for", lambda mesh: grid)
    brief = MovingBrief("P6-P6", 1, 2, 2, 2, 810, 54, 8, "delivery")
    ex = brief.example()
    episode = Episode.from_example(ex, budget=2)
    episode.step("302")
    state = episode.step("301")
    trial = dict(request=asdict(brief), id=ex.id, **state.record())
    # Every move ties in the synthetic table. The earliest trial must be retained.
    assert validate(brief, trial) == "302"
    with pytest.raises(ValueError, match="history"):
        validate(brief, trial | {"best": "301"})
    with pytest.raises(ValueError, match="beam placement"):
        validate(brief, trial | {"id": "wrong"})
    trial["attempts"][0]["nominal"] += 0.1
    with pytest.raises(ValueError, match="history"):
        validate(brief, trial)
