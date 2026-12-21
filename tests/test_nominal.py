from copy import deepcopy
from types import SimpleNamespace

import pytest

from nanollm.gears.tournament import fingerprint
from nanollm.revision import nominal as n


def example():
    choices = [dict(move=f"0{i}0", short=s) for i, s in enumerate([0.3, 0.8, 0.8, 0.4, 0.5])]
    row = {f"{k}-{j}": move for k in n.METHODS for j, move in enumerate(choices, 1)}
    return choices, dict(study=n.q.read(n.CONFIG), requests=[dict(selected=row)])


@pytest.mark.parametrize(
    "passes,expected",
    [([], "010"), ([0, 2, 3], "020"), ([1, 2], "010"), ([0, 3], "030"), ([4], "040")],
)
def test_turn_filter_uses_short_order_among_passes(passes, expected):
    rows, _ = example()
    ok = {v["move"]: i in passes for i, v in enumerate(rows)}
    assert n.choose(rows, ok) == dict(original="010", filtered=expected, nominal_passes=len(passes))
    with pytest.raises(ValueError, match="distinct"):
        n.choose([*rows[:-1], rows[0]], ok)


def test_select_disjoint_from_previous(monkeypatch):
    old = [dict(slot=0, id=f"{i}:0") for i in range(24)]

    def orders(rows, end):
        return [(s, SimpleNamespace(id=f"{i}:{s}")) for i in range(24) for s in range(end)]

    monkeypatch.setattr(n.transfer, "select", orders)
    new = n.selected([], {"requests": old}, 1, 2)
    assert len(new) == 48 and [r.id for _, r in new][:2] == ["0:1", "0:2"]
    old[0]["id"] = "changed"
    with pytest.raises(ValueError, match="subset"):
        n.selected([], {"requests": old}, 1, 2)


def test_lock_before_any_stress(tmp_path):
    _, plan = example()
    initial = n.phase(plan)
    assert initial["config"]["cases"] == {"nominal": {}}
    assert initial["config"]["refine_per_cell"] == 1
    with pytest.raises(FileNotFoundError, match="Seal"):
        n.evaluate(plan, tmp_path, "challenge", 1)
    cases = {
        (0, f"0{i}0"): dict(nominal=dict(admissible=i == 2), half_step=dict(admissible=i == 0))
        for i in range(5)
    }
    lock = n.lock_choices(plan, {"build": "fixed"}, cases)
    assert lock["decisions"][0]["editor"]["filtered"] == "020"
    other = deepcopy(cases)
    for row in other.values():
        row["half_step"]["admissible"] = True
        row["far"] = {"admissible": False}
    assert lock == n.lock_choices(plan, {"build": "fixed"}, other)
    challenges = n.phase(plan, lock)
    assert list(challenges["config"]["cases"]) == ["near", "far", "reverse"]
    assert challenges["lock"] == fingerprint(lock)
    assert challenges["config"]["refine_per_cell"] == 0
    changed = deepcopy(plan)
    changed["requests"][0]["selected"]["editor-4"]["short"] += 0.01
    with pytest.raises(ValueError, match="proposals"):
        n.phase(changed, lock)


def test_changed_short_choice(monkeypatch):
    trials = [dict(code="00" + str(i), robust=i / 10) for i in range(5)]
    monkeypatch.setattr(n.episode, "trace", lambda row, codes: dict(attempts=trials))
    choices = {
        k: dict(move="004", short_utility=0.4, actions=[t["code"] for t in trials])
        for k in n.METHODS
    }
    assert len(n.menu(None, choices)) == 30
    choices["editor"]["move"] = "002"
    with pytest.raises(ValueError, match="winner"):
        n.menu(None, choices)
