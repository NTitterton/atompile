"""The paired test gets exactly one vote per unseen background."""

import json
from itertools import product

import pytest

from nanollm.workshop import opposite_teeth as lab

s = lab.score
YES, NO, MIX = (True, True), (False, False), (True, False)


@pytest.mark.parametrize(
    ("left", "right", "label"),
    [
        (YES, YES, "both_pass"),
        (NO, NO, "both_fail"),
        (YES, NO, "9"),
        (NO, YES, "1"),
        (MIX, NO, "split"),
        (YES, MIX, "split"),
    ],
)
def test_neither_time_step_can_break_ties(left, right, label):
    assert s.classify(left, right) == label


@pytest.mark.parametrize(
    ("first", "second", "label"),
    [
        ("9", "1", "predicted"),
        ("1", "9", "opposite"),
        ("9", "9", "same"),
        ("split", "1", "split"),
        ("1", "both_fail", "tie"),
        ("both_pass", "both_pass", "tie"),
    ],
)
def test_both_openings_are_required(first, second, label):
    assert s.reversal((first, second)) == label


def test_invalid_marks_are_not_failures():
    for marks in ((False,), (False, 1), (True, None), (False, False, False)):
        with pytest.raises(ValueError):
            s.classify(YES, marks)


def test_old_controls_are_two_edits_on_different_backgrounds():
    old, first, nominal = lab.references(s.settings())
    assert not set(first["names"]) - set(nominal["names"])
    assert len(old["drafts"]["test"]) == 480
    pairs = s.controls(first)
    assert pairs["244"] == ["2223200001111130", "2223200000111130"]
    assert pairs["1739"] == ["2202011101102211", "2202011100102211"]
    index = next(r for r in first["cases"] if r["index"] == 244)
    index["edited"] = index["original"]
    with pytest.raises(ValueError):
        s.controls(first)


def test_offset_values_and_directions():
    for i, j, t in s.GRID:
        case, mode, clock = lab.start(i, j, t)
        assert mode == {"dt": 0.005 if t == "5fs" else 0.00125, "pitches": 16}
        assert case["cold"] and not case["start"] and case["pitch_ps"] == 42
        assert type(case["load_pn_nm"]) is float
        assert case["load_pn_nm"] == -s.LOADS[i]
        assert clock == {0: 5, 8: 13}[j]


def fixture():
    # Synthetic balanced labels only. These are never candidate designs for simulation.
    drafts = ["2X" + format(i, "07b") + "Y323020" for i in range(64)]
    controls = {"a": ["3" * 16, "0" * 16]}
    plan = dict(controls=controls, drafts=drafts, assignments=s.expand(drafts))
    table = {(w, *key): False for w in s.names(plan) for key in s.GRID}
    return plan, table


def test_primary_and_five_setting_scores_are_separate():
    p, table = fixture()
    for _, a, b, _ in p["assignments"][:32]:
        for t, i in product(s.STEPS, range(5)):
            table[a, i, 0, t] = table[b, i, 8, t] = True
    out = s.summary(table, p)
    assert out["primary"] == 32 and not out["majority"] and len(out["all_five"]) == 32
    _, a, b, _ = p["assignments"][32]
    for t in s.STEPS:
        table[a, 2, 0, t] = table[b, 2, 8, t] = True
    out = s.summary(table, p)
    assert out["primary"] == 33 and out["majority"] and len(out["all_five"]) == 32
    assert out["by_load"][2]["versus_11"]["8"]["01"] == {"gain": 33, "both_fail": 31}
    table[b, 2, 8, "5fs"] = False
    assert s.summary(table, p)["by_load"][2]["outcomes"] == {"predicted": 32, "tie": 31, "split": 1}
    del table[a, 0, 8, "5fs"]
    with pytest.raises(ValueError):
        s.summary(table, p)


def test_undeclared_drawing_does_not_fill_a_missing_cell():
    plan, table = fixture()
    table["1" * 16, 0, 8, "1.25fs"] = table.popitem()[1]
    with pytest.raises(ValueError):
        s.summary(table, plan)


def test_no_output_for_unknown_phase_or_malformed_word(tmp_path):
    with pytest.raises(ValueError):
        lab.path(tmp_path, "record", "1" * 16)
    with pytest.raises(ValueError):
        lab.path(tmp_path, "measure", "../file")
    folder = tmp_path / "repeat"
    folder.symlink_to(tmp_path)
    with pytest.raises(ValueError):
        lab.path(tmp_path, "repeat", "1" * 16)


def test_precommitted_inventory():
    if not s.PLAN.exists():
        pytest.skip("Run the draw command to check the selected sample")
    plan = json.loads(s.PLAN.read_bytes())
    assert plan["experiment"] == s.PIN
    assert s.inventory(plan["drafts"], set(), set()) == plan["inventory"]
    assert len(set(s.names(plan))) == 260
    assert len(s.GRID) == 20
    assert plan["assignments"] == s.expand(plan["drafts"])
    w = s.d.complete(plan["drafts"][7], "32")
    shifted = w[5:] + w[:5]
    with pytest.raises(ValueError):
        s.inventory(plan["drafts"], {s.d.previous.cycle(shifted)}, set())
    with pytest.raises(ValueError):
        s.inventory(plan["drafts"], set(), {int(w, 4)})
    with pytest.raises(ValueError):
        s.inventory([plan["drafts"][0]] * s.DRAW, set(), set())
