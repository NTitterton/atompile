"""Verify the two orderings, termination and incumbent rules."""

import copy
from pathlib import Path

import pytest

from nanollm.workshop import swap_search as s


@pytest.mark.parametrize("policy", ["random", "local"])
def test_choosing_once(policy):
    final, rows = s.run(240318, policy, rounds=1)
    assert final["charged"] == 8
    assert final["pair_mDa"] == 122668411
    a = rows[0]
    assert a["available"] == 389
    assert a["chosen"] is None or a["score_A2"] > a["initial_A2"]
    expected = max(
        [a["initial_A2"], *[q["score_A2"] for q in a["attempts"] if q["result"] == "scored"]]
    )
    assert final["score_A2"] == expected
    assert s.run(240318, policy, rounds=1, history=rows) == (final, rows)
    changed = copy.deepcopy(rows)
    changed[0]["after"] = "0" * 64
    with pytest.raises(ValueError, match="exchange record"):
        s.run(240318, policy, rounds=1, history=changed)
    with pytest.raises(ValueError, match="final shape"):
        s.recover(final)


def test_cost_order():
    a = s.p.Exchange((1, 2), (3, 4))
    b = s.p.Exchange((4, 5), (3, 8))
    r = s.p.Margins(125, {a.remove: 1.0, b.remove: 4.0}, {a.fill: 3.0, b.fill: 7.0})
    assert s.order(4, 2, "local", [a, b], r) == [b, a]
    assert s.order(4, 2, "random", [a, b], None) == s.order(4, 2, "random", [b, a], r)
    with pytest.raises(ValueError, match="order"):
        s.order(2, 2, "oracle", [], None)
    with pytest.raises(ValueError, match="Unknown search"):
        s.origin(True)
    with pytest.raises(ValueError, match="number of rounds"):
        s.run(240317, "random", rounds=0)


def test_stored_failures(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import swap_body

    assert swap_body.header()["rules"] == s.PIN
    assert s.score(None, dict(result="solver")) is None
    with pytest.raises(ValueError, match="score"):
        s.score(None, dict(result="scored", score_A2=float("nan")))
