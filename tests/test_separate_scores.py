"""Pair response changes within drawings, retaining all failures."""

import numpy as np
import pytest

from atompile import separate_scores as a
from atompile.fetch import digest

s, d = a.s, a.d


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


def test_reverse_stability():
    original = s.indices("test", "shuffled")
    for j, role in enumerate(a.p.ROLES):
        x = original[:, j, 7].tolist()
        assert a.stability(x, x, role, "reversed") == dict(
            answer=480, position=0, changed=0, neither=0
        )
        inverse = original[:, j, 8].tolist()
        assert a.stability(x, inverse, role, "reversed")["position"] == 480
        assert a.stability(x, x, role, "mirrored")["position"] == (480 if j else 0)


def test_common_games():
    if not s.PLAN.exists():
        pytest.skip("Needs original drawings")
    forms = s.fresh(digest(s.PLAN))
    cfg = s.original.settings()["sources"]
    model = d.read(a.p.TASKS, cfg[str(a.p.TASKS)])["model"]
    old = {
        v: {r: {k: [0] * 480 for k in a.prior.voting.TEAMS} for r in a.p.ROLES}
        for v in s.original.VIEWS
    }
    ours = {v: {r: {k: [0] * 480 for k in a.voting.TEAMS} for r in a.p.ROLES} for v in s.VIEWS}
    games = np.full((480, 16, 16), 2_000_000, np.int64)
    counts = np.full((480, 16), 32, np.int64)
    tied = a.compare(forms, ours, old, games, counts, model)
    assert tied["primary"]["equal"] == 480 and not tied["primary"]["benefit"]
    assert tied["views"]["reversed"]["league"]["mean"] == 0.25
    ours["shuffled"]["designer"]["league"] = [1] * 480
    games[:, 1, :] += 1_000_000
    counts[:, 1] = 48
    good = a.compare(forms, ours, old, games, counts, model)
    assert good["primary"]["benefit"] and good["primary"]["mean"] == 0.125
    assert good["within"]["fixed"]["robust"] == 16 * 480
    assert all(v["mean"] == 0 for v in good["matched"]["standard"].values())
    assert good["matched"]["shuffled"]["league"]["same"] == 0
    ours["reversed"]["inspector"].pop("fixed")
    with pytest.raises(ValueError):
        a.compare(forms, ours, old, games, counts, model)


def test_published_result():
    if not s.RESULT.exists():
        pytest.skip("Awaiting scores")
    report = d.read(s.RESULT, digest(s.RESULT))
    assert d.encode(report) == d.encode(
        a.grade(digest(s.PRED), digest(s.GEARS), digest(s.original.PRED))
    )
    assert (
        report["primary"]["higher"] + report["primary"]["equal"] + report["primary"]["lower"] == 480
    )
    assert sum(report["paired"]) == report["primary"]["net"]
