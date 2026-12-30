"""Confirm that a cold reverse start has its own label and both steps must pass."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import motion_trials as m


def panel():
    def one(i):
        return dict(
            ok=True,
            blocked=False,
            passed=True,
            mean_torque_pN_nm=900 + i / 10,
            power_nW=4.0,
            supply_eV=50.0,
            status="completed",
            rejected=[],
        )

    return {step: {m.pilot.start(i): one(i) for i in range(m.N)} for step in m.old.PANELS}


def fail(groups, step, code):
    item = groups[step][m.pilot.start(code)]
    item.update(ok=False, passed=False, rejected=["slow"])


def test_separate_the_two_drives_and_keep_losses():
    first = panel()
    second = deepcopy(first)
    fail(first, "1.25fs", 127)
    fail(second, "5fs", 123)
    fail(second, "5fs", 6)
    fail(second, "1.25fs", 6)
    guess = np.ones(m.N, dtype=bool)
    z = m.outcomes({m.REFERENCE: first}, {"new": second}, "new", {"new": {"test": guess}})
    p = z["primary"]
    assert (p["passed_reference"], p["passed_candidate"], p["change"]) == (127, 126, -1)
    assert p["gained"] == [[15, "torque", "cold_reverse"]]
    assert len(p["lost"]) == 2 and p["matched"] == 125
    row = z["results"]["new"]
    assert row["starts"]["gained"]["torque"]["cold_reverse"] == 1
    assert row["starts"]["lost"]["speed"]["cold_reverse"] == 1
    assert row["starts"]["lost"]["torque"]["cold_forward"] == 1
    assert row["estimates"]["test"]["false_pass"] == 2
    assert row["estimates"]["test"]["false_reject"] == 0


def test_every_required_pair_once():
    groups = panel()
    assert m.matched(groups).all()
    del groups["5fs"][m.pilot.start(0)]
    with pytest.raises(ValueError):
        m.matched(groups)
    with pytest.raises(ValueError):
        m.counts(np.ones(m.N))
    with pytest.raises(ValueError):
        m.matrix({"test": {}}, {}, [])
    with pytest.raises(ValueError):
        m.outcomes({m.REFERENCE: panel()}, {m.REFERENCE: panel()}, m.REFERENCE, {m.REFERENCE: {}})


def test_read_original_records():
    from nanollm.workshop import tooth_motion as t

    if not t.REPORT.is_file():
        pytest.skip("Need original motion evidence")
    plan, data = t.archive("check", None, None)
    config = t.f.settings()
    expected = m.old.unpack(plan, config, data)
    drawings = {k: plan["drawings"][k]["drawing"] for k in expected}
    actual = m.matrix(drawings, config, data)
    assert actual == expected
    reference = m.matched(actual[m.REFERENCE])
    assert int(reference.sum()) == 111
    assert m.counts(reference)["torque"]["cold_reverse"] == 5
    with pytest.raises(ValueError):
        m.matrix(drawings, config, data[::-1])
