"""Check the paired launch counts and the intact limits at both time steps."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def review(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import turn_sensitivity

    return turn_sensitivity


def test_refinements_preserve_the_committed_selection(review):
    exp = review.experiment
    config = exp.rec.load(exp.CONFIG)
    name = config["programs"][0]
    row = {"mesh": "H16-S16", "cohort": "reserved", "position": 27}
    assert exp.steps(config, 21, row, name) == [5, 2.5, 1.25]
    assert exp.steps(config, 21, dict(row, position=29), name) == [5, 2.5]
    assert exp.steps(config, 14, row, name) == [5, 2.5, 1.25, 0.625]
    assert exp.steps(config, 21, dict(row, mesh="S8-H16"), name) == []
    assert exp.steps(config, 21, dict(row, cohort="earlier"), name) == []


def test_changes_retain_failures_and_pair_whole_menus(review):
    a = [
        dict(
            index=j // 4,
            motion=j,
            passed=True,
            failure="",
            credit=0.75,
            work=0.75,
            reaction_nn=4,
            relative_error=0.001,
            case=review.CASES[j % 4],
        )
        for j in range(8)
    ]
    b = list(a)

    def fail(row):
        return dict(row, passed=False, failure="support", credit=0, reaction_nn=13)

    a[1] = fail(a[1])
    b[4] = fail(b[4])
    b[5] = fail(b[5])
    out = review.compare(a, b)
    assert out["requests"] == 2 and out["complete"] == 1
    assert (out["gained"], out["lost"]) == (1, 1)
    assert out["gained_grades"] == 2 and out["lost_grades"] == 1
    assert out["credit"]["largest"] == 0.75 and out["change"] == 0.75 / 8
    assert out["force"]["largest"] == 9 and out["shared_work"]["n"] == 5
    with pytest.raises(ValueError, match="pairing"):
        review.compare(a, b[::-1])
    with pytest.raises(ValueError, match="conditions"):
        review.compare(a[:-1], b[:-1])


@pytest.mark.parametrize("index,codes", [(10, ("231", "100")), (14, ("121", "101"))])
def test_wheel_repeats_have_matching_flags_at_both_steps(review, index, codes):
    item = json.loads(review.WHEEL[index].read_bytes())
    assert (item["left"]["code"], item["right"]["code"]) == codes
    a, b = item["measurements"]
    for code in codes:
        x = a["placements"][code]["trials"]
        y = b["placements"][code]["trials"]
        assert list(x) == list(y) == list(review.CASES)
        assert all(x[k]["failed"] == y[k]["failed"] for k in x)
        assert sum(x[k]["credit"] for k in x) / 4 == a["placements"][code]["mean"]


def test_archive_and_wheel_decisions(review):
    exp = review.experiment
    if not (exp.DATA / "manifest.json").is_file():
        pytest.skip("Requires the Full Turns supplement")
    plan = exp.Plan.load()
    assert len(plan.jobs) == 3106
    outcomes = review.live(plan)
    assert len(outcomes) == 16
    assert all(a["passed"] == b["passed"] == c["passed"] for _, _, _, a, b, c in outcomes)
    assert any(abs(a["credit"] - b["credit"]) > 1e-4 for _, _, _, a, b, c in outcomes)
    # Grade each distinct published motion under every applicable support requirement.
    for (i, _), links in plan.links.items():
        for m in links:
            r = review.grade(plan, i, m, 5, plan.original[m])
            assert bool(r["failure"]) != r["passed"]
