"""Exercise contact policy reporting with fake delivery measurements and fixed decisions."""

from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import disjoint as dj
from nanollm.gears import turn_arrays as ta


@pytest.fixture
def referee(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import field_results

    return field_results


def test_registered_fields_before_grades(referee):
    locked = referee.records.read(Path("reports"), "short")
    reserved = dj.questions()
    for role, questions in [("disjoint", reserved), ("test", dj.exam.questions())]:
        maps = referee.decisions(locked[role], questions)
        assert len(maps) == 60
        if role == "disjoint":
            ok = dj.mask(questions)
            for v in maps.values():
                assert ok[np.arange(336), v].all()
    with pytest.raises(ValueError):
        referee.decisions(locked["test"], reserved)


def test_restricted_contacts_cannot_win_by_using_forbidden_codes(referee):
    rows = tuple(dj.questions())
    allowed = dj.mask(rows)
    n = len(rows)
    first = allowed.argmax(1)
    last = ta.N - 1 - allowed[:, ::-1].argmax(1)
    turns = np.zeros((n, ta.N, 4))
    turns[~allowed] = 1
    turns[np.arange(n), first, :3] = 0.8
    turns[np.arange(n), last, :2] = 0.4
    game = ta.Game(rows, turns, turns > 0)
    methods = {key: first if key.startswith("field.") else last for key in referee.records.names()}
    why = {"synthetic": ~game.passed}
    pairs = [referee.records.source.recipe()["primary"]]
    cfg = dict(draws=64, seed=3, percentiles=[5, 95])
    x = referee.score(game, methods, pairs, allowed, {"energy": turns}, why, cfg)
    assert x["baselines"]["actions"] == 7 and x["baselines"]["possible"] == 0
    assert x["baselines"]["oracle"]["delivery"] == pytest.approx(0.6)
    assert x["scores"]["field.league"]["passed"] == 3 * n
    assert len(x["seeds"]) == 45 and len(x["cells"]) == 24
    comparison = x["paired"][0]
    assert comparison["cases"]["common"] == 2 * n
    assert comparison["cases"]["energy"]["delta"] == pytest.approx(0.4)
    assert comparison["delivery"]["interval"] == pytest.approx([0.4, 0.4])
    assert comparison["delivery"]["cells"] == pytest.approx(0.4)
    assert (
        sum(z["policies"]["field.league"]["failures"]["synthetic"] for z in x["by_mesh"].values())
        == n
    )
    for bad in [dict(methods, extra=first), {**methods, "contact.sft": (~allowed).argmax(-1)}]:
        with pytest.raises(ValueError):
            referee.score(game, bad, pairs, allowed, {}, why, cfg)
    with pytest.raises(ValueError):
        referee.score(game, methods, pairs, allowed, {}, {"missing": game.passed}, cfg)
