"""No test repair, no test-time selection, one perturbation shared by contenders."""

import copy

import pytest

from nanollm.rival import evaluation as ev
from nanollm.rival import game as g
from nanollm.rival import league


def test_winner_is_first_maximum():
    moves = {"example": [[1], [2], [3]]}
    assert ev.select(moves, {"example": [0.2, 0.3, 0.3]}) == {"example": [2]}
    with pytest.raises(ValueError):
        ev.select(moves, {"example": [0.2, float("nan"), 0.3]})


@pytest.fixture
def small(monkeypatch, tmp_path):
    cfg = copy.deepcopy(g.settings())
    cfg["design"]["start"] = cfg["design"]["start"][1:3]
    cfg["training"].update(seeds=[3421], rounds=2)
    cfg["refine"]["installations"] = 2
    cfg["endurance"]["installations"] = 2
    cfg["warm_start"]["epochs"] = 1
    for i, k in enumerate(("test", "challenge", "validation")):
        cfg[k].update(seed=81230 + i, installations=3)
    monkeypatch.setattr(g, "settings", lambda: cfg)

    def synthetic_abort(*args):
        return dict(
            status="unseated",
            steps=0,
            reason="test",
            accurate=False,
            admissible=False,
            failed=["unseated"],
            utility=-1.0,
            credit=0.0,
        )

    monkeypatch.setattr(g, "launch", synthetic_abort)
    training = tmp_path / "training"
    league.train(training, [3421], cfg["training"]["arms"], workers=1)
    candidates = ev.catalog(training)
    spec = ev.admitted("validation", candidates)
    ev.assess(tmp_path, "validation", spec, 1, offset=1)
    with pytest.raises(ValueError, match="Incomplete panel"):
        ev.selection(candidates, tmp_path)
    ev.assess(tmp_path, "validation", spec, 1, stop=1)
    seal = ev.selection(candidates, tmp_path)
    return candidates, seal


def test_admit_locked_groups_and_replay(small, tmp_path, monkeypatch):
    pool, seal = small
    assert len(set(ev.challenges(seal["challenge"]))) == 3
    paths = [tmp_path / v for v in ("candidates.json", "selection.json")]
    ev.publish(paths[0], pool, verify_only=False)
    ev.publish(paths[1], seal, verify_only=False)
    with pytest.raises(ValueError, match="SHA-256"):
        ev.open_release("test", *paths, "wrong")
    spec = ev.open_release("test", *paths, ev.digest(paths[1]))
    mapping = spec[0]["groups"]
    # All actors kept the same first opening. A single measurements table
    # supports the comparisons, with no duplicate launches.
    assert all(v == [0, 1] for v in mapping.values())
    assert spec[1][1] == spec[1][0].intact()
    ev.assess(tmp_path, "test", spec, 1)
    monkeypatch.setattr(g, "launch", lambda *_: pytest.fail("Replay must read saved outcomes"))
    ev.assess(tmp_path, "test", spec, 1, verify_only=True)
    rows, _ = ev.read(tmp_path, "test", spec)
    assert len(rows) == 3 and len(rows[0]) == 2
    with pytest.raises(ValueError):
        ev.assess(tmp_path, "test", spec, 1, stop=4)


def test_swap_winner_or_challenge_is_detected(small):
    pool, seal = small
    altered = copy.deepcopy(seal)
    altered["winners"]["original"][2] -= 0.1
    with pytest.raises(ValueError, match="committed"):
        ev.admitted("test", pool, altered)
    altered = copy.deepcopy(seal)
    altered["challenge"][1]["installation"][1] += 0.01
    with pytest.raises(ValueError, match="learned stress"):
        ev.admitted("challenge", pool, altered)
    altered = copy.deepcopy(pool)
    altered["training"]["league-3421"]["totals"]["launches"] -= 1
    with pytest.raises(ValueError, match="budget"):
        ev.check_catalog(altered)


def test_matched_full_pipeline(small, tmp_path):
    from nanollm.rival import results

    pool, seal = small
    for stage in ev.STAGES[1:]:
        spec = ev.admitted(stage, pool, seal)
        ev.assess(tmp_path, stage, spec, 1)
    report = results.result(tmp_path, pool, seal)
    assert report["primary"]["interval"] == [0.0, 0.0]
    assert report["fits"]["totals"]["launches"] == 320
    assert report["panels"]["test"]["physical_launches"] == 24
    assert report["panels"]["test"]["averages"]["league"]["passed"] == 0
    assert report["stability"]["endurance"]["direct"]["gained"] == 0


def test_pool_seed_changes_before_resampling_installations():
    import numpy as np

    from nanollm.rival import results

    cfg = g.settings()["analysis"]
    left = np.array([[1.0, 0.5, 0.0], [0.5, 0.0, 1.0], [0.0, 1.0, 0.5]])
    right = np.array([[0.25], [0.25], [0.25]])
    row = results.paired(left, right, results.draw(3, cfg), cfg["percentiles"])
    assert row["interval"] == [0.25, 0.25]
    assert row["by_seed"] == [0.25] * 3


def test_separate_common_work_from_coverage():
    from nanollm.rival import results

    def row(credit, positive, stored):
        failed = credit is None
        return dict(
            status="completed",
            admissible=not failed,
            failed=["support"] if failed else [],
            credit=credit or 0.0,
            positive_work_ev=positive,
            load_work_ev=(credit or 0.5) * (positive + stored),
            delta_energy_ev=-stored,
        )

    first = [row(0.5, 2.0, 1.0), row(0.8, 4.0, 0.0), row(1.0, 1.0, 0.0), row(None, 2.0, 0.0)]
    second = [row(0.7, 1.0, 0.0), row(0.8, 4.0, 0.0), row(None, 1.0, 0.0), row(None, 2.0, 0.0)]
    a = results.scores([[first, first]])
    b = results.scores([[second]])
    z = results.common(a, b)
    assert z["observations"] == 4 and z["left_only"] == 2 and z["right_only"] == 0
    assert z["left"]["fraction"] == pytest.approx(4.7 / 7.0)
    assert z["right"]["fraction"] == pytest.approx(3.9 / 5.0)
    assert z["left"]["average"] == pytest.approx(0.65)
    first[0]["credit"] += 0.1
    with pytest.raises(ValueError, match="energy"):
        results.scores([[first]])
