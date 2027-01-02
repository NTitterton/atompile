"""Pair response changes within drawings, retaining all failures."""

import numpy as np
import pytest

from atompile import shuffled_scores as a
from atompile.fetch import digest

s, d = a.s, a.d


def test_mirror_cases():
    left = s.indices("test", "shuffled")
    after = s.indices("test", "mirrored")
    cuts = left[:, 0, 0].tolist()
    same = after[:, 0, 0].tolist()
    assert a.stability(cuts, cuts, "designer") == dict(
        answer=480, position=0, neither=0, changed=0, net=480, mean=1.0
    )
    assert a.stability(cuts, same, "designer")["net"] == -480
    assert a.stability(cuts, after[:, 0, 2].tolist(), "designer")["neither"] == 480
    opening = left[:, 1, 3].tolist()
    assert a.stability(opening, opening, "inspector") == dict(
        answer=480, position=480, neither=0, changed=0
    )
    with pytest.raises(ValueError):
        a.stability([True] * 480, cuts, "designer")


def test_interval_sign():
    if not s.PLAN.exists():
        pytest.skip("Requires proposed drawings")
    forms = s.fresh(digest(s.PLAN))
    cfg = s.settings()["primary"]
    levels = np.full(480, 64_000_000, np.int64)
    result = a.interval(forms, levels, cfg)
    assert result["benefit"] and result["interval"] == [0.5, 0.5] and result["higher"] == 480
    levels[::4] *= -1
    changed = a.interval(forms, levels, cfg)
    assert changed["lower"] == 120 and changed["mean"] == 0.25
    assert changed["interval"][0] < 0.25 < changed["interval"][1]
    levels[0] = np.iinfo(np.int64).min
    with pytest.raises(ValueError):
        a.interval(forms, levels, cfg)


def test_no_shuffled_advantage_on_a_constant_game():
    if not s.PLAN.exists():
        pytest.skip("Needs released questions")
    forms = s.fresh(digest(s.PLAN))
    rng = np.random.default_rng(62)
    player = {
        k: {r: {t: rng.integers(16, size=480).tolist() for t in a.voting.TEAMS} for r in a.p.ROLES}
        for k in s.VIEWS
    }
    games = np.full((480, 16, 16), 2_000_000, np.int64)
    covered = np.full((480, 16), 32, np.int64)
    model = d.read(a.p.TASKS, s.settings()["sources"][str(a.p.TASKS)])["model"]
    result = a.compare(forms, player, games, covered, model)
    assert result["primary"]["equal"] == 480 and not result["primary"]["benefit"]
    for view in s.VIEWS:
        for r in result["views"][view].values():
            assert r["team_regret"] == r["uniform_regret"] == 0
            assert r["optimal"] == 480 and r["mean"] == 0.25
    player["mirrored"]["designer"].pop("mixed-fixed")
    with pytest.raises(ValueError):
        a.compare(forms, player, games, covered, model)


def test_published_result():
    if not s.RESULT.exists():
        pytest.skip("Awaiting scores")
    report = d.read(s.RESULT, digest(s.RESULT))
    assert d.encode(report) == d.encode(a.grade(digest(s.PRED), digest(s.GEARS)))
    assert (
        report["primary"]["higher"] + report["primary"]["equal"] + report["primary"]["lower"] == 480
    )
    assert sum(report["paired"]) == report["primary"]["net"]
