"""Check the review against made-up outcomes before the final launch sweep."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_practice_replay import trial

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/workshop/practice_review.py"
old = sys.path[:]
try:
    r = SimpleNamespace(**runpy.run_path(str(SCRIPT)))
finally:
    sys.path[:] = old
s, a = r.s, r.a


def example_rows():
    rows = a.questions()
    items = [trial(q, i) for i, q in enumerate(rows[:384])]
    for q in items:
        for i, t in enumerate(q["choices"]):
            if q["event"] == "output":
                t.update(starts=32, passing=32 if t["qualified"] else 8, within_budget=i != 3)
                if not t["qualified"]:
                    t["floor_pN_nm"] = None
            if q["event"] == "diameter":
                t.update(cycle="passed" if t["qualified"] else "unresolved")
        if q["event"] == "mount":
            q["choices"][3]["action"] = q["choices"][0]["action"]
    return s.validate(dict(version=s.VERSION, receipt=s.RECEIPT, items=items))


def example():
    items = example_rows()
    groups = r.c.rule(items)
    grade = s.compare(items, groups["original"], groups["rotated"])
    rule = r.player(items, groups, grade)
    players = dict.fromkeys(["base", "rule"], rule)
    replies = {
        view: {k: (s.physical(1, view), 0.07) for k in subset} for view, subset in groups.items()
    }
    scores = r.c.collect(items, [replies])
    players["inkling"] = r.player(items, replies, scores)
    return r.render(items, players, dict(synthetic=True))


def test_six_outcomes_per_question_and_provenance():
    raw = example().decode()
    assert "default-src 'none'" in raw
    assert "fetch(" not in raw and "innerHTML" not in raw and "__SESSION__" not in raw
    marker = '<script id="data" type="application/json">'
    data = raw.split(marker, 1)[1].split("</script>", 1)[0]
    assert "<" not in data
    embedded = s.parse(data)
    assert embedded["version"] == s.RECEIPT
    assert embedded["evidence"] == dict(synthetic=True)
    assert len(embedded["original"]) == 384 and len(embedded["rotated"]) == 288
    assert embedded["players"]["inkling"]["rotated"][0] == 4
    prompts = a.questions()
    items = example_rows()
    for view in s.ORDERS:
        for q, answered in zip(
            (q for q in items if view == "original" or q["event"] != "forecast"),
            embedded["players"]["inkling"][view],
            strict=True,
        ):
            if q["event"] == "forecast":
                assert answered == [1, 0.07]
            else:
                assert answered == s.physical(1, view)
    for original, row, q in zip(prompts[:384], embedded["original"], items, strict=True):
        answers = [f"{k} {v}" for k, v in zip(s.LETTERS, row["options"], strict=True)]
        assert "\n".join([row["head"], *answers, row["tail"]]) == original["prompt"]
        assert row["best"] == s.best(q)
        assert len(row["observed"]) == 6
        for j in range(6):
            assert row["values"][j] == s.one(q, (j, 1.0))[r.c.PRIMARY[q["event"]]]
        if q["event"] == "mount":
            assert row["action"][0] == row["action"][3]
        if q["event"] == "repair":
            assert row["missing"] == -0.25
            assert "draft kept" in row["observed"][0]
        if q["event"] == "output":
            assert "499.000 pN nm" in row["observed"][1]
            assert "over mass limit" in row["observed"][3]
        if q["event"] == "diameter":
            assert "unresolved" in row["observed"][2]


def test_reject_changed_grade_or_order():
    items = example_rows()
    groups = r.c.rule(items)
    grade = s.compare(items, groups["original"], groups["rotated"])
    grade["original"]["output"]["qualified"] += 1
    with pytest.raises(ValueError, match="score"):
        r.player(items, groups, grade)
    with pytest.raises(ValueError, match="orders"):
        r.render(list(reversed(items)), {}, {})
    prompts = {(u["view"], u["id"]): u for u in a.questions()}
    prompts["rotated", items[0]["id"]]["prompt"] += " extra"
    with pytest.raises(ValueError, match="physical"):
        r.question(items[0], prompts)


@pytest.mark.skipif(not r.PAGE.exists(), reason="Publish the review after all simulations finish")
def test_published_review():
    assert r.build() == r.PAGE.read_bytes()
