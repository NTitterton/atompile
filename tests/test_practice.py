"""Exercise the public scorer without consuming any unfinished measurements."""

from __future__ import annotations

import json
import math
from copy import deepcopy

import pytest

from atompile import practice as s
from nanollm.workshop import practice_results as g

b = g.b


@pytest.fixture(scope="module")
def cases():
    return b.recover(s.RECEIPT)


def test_unambiguous_format():
    universe = [
        dict(id="a", event="light"),
        dict(id="b", event="forecast"),
        dict(id="c", event="mount"),
    ]
    lines = [
        '{"id":"a","answer":"A"}',
        '{"id":"a","answer":"A"}',
        '{"id":"b","answer":"E","probability":0.73}',
        '{"id":"c","answer":"C","probability":0.8}',
        '{"id":"x","answer":"F"}',
        '{"id":"c","answer":"A","answer":"B"}',
    ]
    answers, issues = s.submission(lines, universe, "original")
    assert answers == {"b": (4, 0.73)}
    assert issues == dict(duplicates=1, invalid=1, unreadable_lines=1, unrecognized_ids=1)
    assert s.submission(lines[:1], universe, "rotated") == ({"a": (3, 1.0)}, {"missing": 1})
    for v in (True, -0.1, 1.1, math.nan, math.inf, "yes", None, 10**500):
        assert s.field(dict(id="a", answer="A", probability=v), True) is None
    for v in ("", "AB", "G", 0, True, [], None):
        assert s.field(dict(id="a", answer=v), False) is None
    assert s.probability([-900.0] * 6) == pytest.approx(1 / 6)
    assert s.probability([1e6, 1.0, 1.0, 1.0, 1.0, 1.0]) == 1.0
    with pytest.raises(ValueError):
        s.probability([1.0] * 5)


def test_known_cycles(cases):
    sample = [
        dict(id=q["id"], event=q["event"], **g.design(q)) for q in cases if q["event"] == "light"
    ]
    solved = s.compare(sample, {}, {}, method="rule")
    original = solved["original"]["light"]
    assert original["exact_best"] == 48
    assert original["qualified"] == original["solvable"] > 0
    assert solved["rotated"]["light"] == original
    assert solved["consistency"]["light"]["same_action_rate"] == 1
    assert (
        s.compare(sample, {}, {}, method="first")["consistency"]["light"]["same_action_rate"] == 0
    )
    coin = s.compare(sample, {}, {}, method="uniform")["original"]["light"]
    assert coin["exact_best"] == pytest.approx(8)


def test_diameter(cases):
    q = next(q for q in cases if q["event"] == "diameter")
    marks = {v["body"]: dict(status="unresolved") for v in q["options"] if v}
    empty = dict(q, **g.design(q, angles=marks))
    none = q["options"].index(None)
    assert s.best(empty) == [none]
    assert s.one(empty, (none, 0.0))["correct_none"] == 1
    assert s.one(empty, None)["optimal"] == 0
    marked = deepcopy(marks)
    for k in marked:
        marked[k]["status"] = "passed"
    full = dict(q, **g.design(q, angles=marked))
    (winner,) = s.best(full)
    assert winner != none and full["choices"][winner]["mass_mDa"] < 122701652
    assert s.one(full, (none, 0.0))["optimal"] == 0
    assert s.one(full, (winner, 0.0))["primary_regret"] == 0.0


def test_output(cases):
    q = cases[0]
    curves = {}
    for i, item in enumerate(q["options"]):
        if item:
            curves[q["data"]["service"], item["body"], item["load"]] = dict(
                mass_mDa=item["mass_mDa"],
                order=i,
                starts=32,
                passing_both=31,
                guaranteed_pN_nm=None,
                min_shared_power_nW=4.0,
                max_shared_input_eV=62.0,
            )

    def result():
        return dict(q, **g.design(q, curves=curves))

    uid = q["options"].index(None)
    assert s.best(result()) == [uid]
    for v in curves.values():
        v.update(passing_both=32, guaranteed_pN_nm=800.0 if v["mass_mDa"] > 123000000 else 750.0)
    eligible = [(v["mass_mDa"], v["order"]) for v in curves.values() if v["mass_mDa"] <= 122701651]
    assert s.best(result()) == [min(eligible)[1]]
    data = s.score([result()], {}, method="oracle")["output"]
    assert data["qualified"] == 1 and data["mean_on_qualified"]["floor_pN_nm"] == 750
    next(iter(curves.values()))["passing_both"] = 31
    with pytest.raises(ValueError):
        result()


def test_repair_credit():
    past = [1] * 7 + [0]
    after = [1] * 6 + [0, 1]
    draft = [dict(action=1, installed_machine=0, installed=0, passed=past)] * 3
    changed = [dict(action=2, installed_machine=2, installed=2, passed=after)] * 3
    task = dict(id="repair.000", event="repair", draft=past, choices=draft + changed)
    assert s.service(after) == s.service(past) == 7 / 16
    data = s.evaluate(
        [task], ['{"id":"repair.000","answer":"D"}'], ['{"id":"repair.000","answer":"A"}']
    )
    old = data["original"]["repair"]
    assert old["change"] == 0 and old["gained_starts"] == old["lost_starts"] == 1
    assert data["consistency"]["repair"]["same_action"] == 1
    assert data["consistency"]["repair"]["same_installed"] == 1
    no = s.evaluate([task], [], [])
    assert no["consistency"]["repair"]["same_installed"] == 0
    assert no["original"]["repair"]["lost_starts"] == 0
    assert no["original"]["repair"]["passed_starts_forfeited"] == 7
    assert (
        s.stability([task], {"repair.000": (0, 0)}, {"repair.000": (2, 0)})["repair"]["same_action"]
        == 1
    )


@pytest.mark.parametrize("outcome", range(6))
def test_status(outcome):
    raw = dict(status=b.LABELS[outcome] if outcome in [1, 2, 3] else "completed")
    sample = dict(ok=outcome == 0, blocked=outcome == 5, passed=outcome in (0, 5))
    assert g.status(raw, sample) == outcome


def test_probabilities():
    qs = [dict(event="forecast", id=f"forecast.{i:03d}", truth=i) for i in range(6)]
    data = s.score(qs, {}, method="first")["forecast"]
    assert data["balanced_accuracy"] == 0.5 and data["brier"] == pytest.approx(5 / 6)
    responses = [
        json.dumps(dict(id=q["id"], answer=s.LETTERS[i], probability=0.25))
        for i, q in enumerate(qs)
    ]
    result = s.evaluate(qs, responses)["original"]["forecast"]
    assert result["balanced_accuracy"] == result["accuracy"] == 1
    assert result["brier"] == pytest.approx((0.75**2 + 5 * 0.25**2) / 6)
    missing = s.score(qs, {}, method=None)["forecast"]
    assert missing["brier"] == 1 and missing["balanced_accuracy"] == 0
    assert s.score(qs[:1], {}, method="first")["forecast"]["balanced_accuracy"] is None
    assert s.evaluate(qs, responses, [])["rotated"] == {}


def test_repair_retention_on_different_rows():
    row = dict(
        id="test.0004",
        installation={},
        prompt="seen",
        candidate=[0, 1, 1, 2, 3, 4, 5],
        passed=[[1] * 8, [1] * 8, [1] * 8, [0] * 8, [1] * 8, [0] * 8, [1] * 8],
    )
    row["score"] = [s.service(y) for y in row["passed"]]
    feedback = [1, 0] * 4
    screen = dict(
        row,
        stage="screen",
        feedback=feedback,
        passed=[feedback, [1] * 8, [1] * 8, [0] * 8, [1] * 8, [1] * 8, feedback],
    )
    screen["score"] = [s.service(y) for y in screen["passed"]]
    task = dict(id="repair.004", event="repair", text="seen", data=dict(source="test.0004"))
    out = g.game(task, {"repair": {"test.0004": (screen, row)}})
    assert out["choices"][0] == out["choices"][1] | {"installed": 1}
    assert out["choices"][2]["installed"] == 0 and out["choices"][2]["passed"] == [1] * 8
    assert out["choices"][4]["installed"] == 5 and out["choices"][4]["passed"] == [0] * 8
    assert out["choices"][5]["installed"] == 0
    with pytest.raises(ValueError):
        g.game(dict(task, text="different"), {"repair": {"test.0004": (screen, row)}})


def test_physical_choice_not_displayed_letter():
    entry = dict(
        event="mount",
        id="mount.001",
        rule=4,
        choices=[dict(action=i, passed=[int(i == 5)] * 8) for i in range(6)],
    )
    ok = s.evaluate(
        [entry], ['{"id":"mount.001","answer":"F"}'], ['{"id":"mount.001","answer":"C"}']
    )
    assert ok["original"]["mount"] == ok["rotated"]["mount"]
    assert ok["rotated"]["mount"]["score"] == 1 and ok["consistency"]["mount"]["same_action"] == 1
    bad = s.evaluate(
        [entry], ['{"id":"mount.001","answer":"F"}'], ['{"id":"mount.001","answer":"F"}']
    )
    assert bad["consistency"]["mount"]["same_action"] == bad["rotated"]["mount"]["score"] == 0
    assert s.score([entry], {}, method="uniform")["mount"]["score"] == pytest.approx(1 / 6)
