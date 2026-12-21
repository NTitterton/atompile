import json
from pathlib import Path

import pytest

from atompile.endurance import matched, prefix_repeat
from nanollm.gears.endurance import chunks, verify


def result(t, passed=True, status="completed", cold=False):
    return dict(
        steps=round(t / 0.005),
        elapsed_ps=t,
        pitch_ps=20,
        cold_start=cold,
        admissible=passed,
        status=status,
        accurate=status == "completed",
        delivery_fraction=0.75 if status == "completed" else None,
        utility=0.7 if passed else -0.45,
    )


def test_survival_includes_ramp_and_first_passage():
    fail = result(192, False, "collision")
    first = [result(320), result(330, True, "completed", True), fail, result(320, False)]
    later = [
        result(3200),
        result(1290, False, "collision", True),
        fail,
        result(640.01, False, "slipped"),
    ]
    stats = prefix_repeat(first, later, 16)
    assert stats["survived_each_turn"] == [3, 3, 2, 1, 1, 1, 1, 1, 1, 1]
    assert stats["passed_one_and_ten"] == 1
    assert matched(first, later)["pass_to_fail"] == 1
    with pytest.raises(ValueError, match="prefix"):
        prefix_repeat(first, [*later[:2], result(3200), later[3]], 16)


def test_every_resolution_covers_the_identical_cases_and_programs():
    plan = json.loads(Path("configs/endurance.json").read_bytes())
    cases = [dict(start=i) for i in range(11)]
    settings = dict(procedure=plan, programs={"arm": [0, 0, 79.75, 0, 2]}, conditions=cases)
    files = list(chunks(settings, "half", "arm"))
    assert len(files) == 2 and sum(len(rows) for _, rows in files) == len(cases)
    assert [item[1] for _, jobs in files for item in jobs] == cases
    row = dict(result(320), dt_ps=0.005, requested_pitches=16)
    prior = dict(results={"arm": {"half_step": [row] * 8}})
    verify(settings, "half", "arm", [row] * 11, prior)
    with pytest.raises(ValueError, match="reproduce"):
        verify(settings, "half", "arm", [dict(row, utility=0)] + [row] * 10, prior)
    with pytest.raises(ValueError, match="integration"):
        verify(settings, "quarter", "arm", [row] * 11, prior)
