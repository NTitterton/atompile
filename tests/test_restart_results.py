"""Sensitivity comparisons keep unavailable and threshold-crossing cases separate."""

import pytest

from atompile import sector_restarts as a


def slope(x, y=None):
    return dict(
        status="resolved",
        pairs={"500": dict(secant_pN_nm=x), "1000": dict(secant_pN_nm=x if y is None else y)},
    )


def test_drift_cancels():
    # A 25 percent change in every absolute stiffness leaves the 1 percent gain intact.
    rec = a.pair((slope(1000), slope(1010)), (slope(1250), slope(1262.5)), 9999.0)
    assert rec["direct"]["grade"] == rec["restarted"]["grade"] == "passed"
    report = a.summarize([rec] * 12)
    assert report["pass_both"] == report["resolved"] == 12
    for data in report["drift"].values():
        assert data["mean_abs_individual_ppm"] == 250000
        assert data["mean_abs_effect_change_ppm"] == 0
        assert data["paired_closer"] == 12 and data["shift_at_least_target"] == 0


def test_mixed_amplitudes():
    a1 = (slope(1000), slope(1001, 1004))
    a2 = (slope(1200), slope(1203, 1205))
    x = a.pair(a1, a2, 4000.0)
    assert x["direct"]["grade"] == "mixed" and x["restarted"]["grade"] == "passed"
    assert x["change_in_effect_ppm"]["500"] == pytest.approx(1500.0)
    assert x["change_in_effect_ppm"]["1000"] == pytest.approx(5000 / 30)
    summary = a.summarize([x] * 8 + [a.pair(a2, a1, 4000.0)] * 4)
    assert summary["into_pass"] == 8 and summary["out_of_pass"] == 4
    assert summary["same_grade"] == summary["pass_both"] == 0


def test_unavailable():
    before = (slope(1000), slope(1005))
    for reason in ("incomplete", "unresolved", "damaged"):
        x = a.pair(before, (slope(1000), dict(status=reason)), 1000.0)
        assert x["parent_drift_ppm"] == {"500": 0.0, "1000": 0.0}
        assert x["edit_drift_ppm"] is None and x["change_in_effect_ppm"] is None
        result = a.summarize([x] * 12)
        assert result["attempts"] == result["unavailable"] == 12
        assert result["pass_both"] == result["out_of_pass"] == 0
        assert result["transitions"] == {"passed.unavailable": 12}
        assert result["drift"] == {}


def test_one_point_differs():
    before = (slope(1500), slope(1515))
    x = a.pair(before, (slope(1500), slope(1490)), 100.0)
    y = a.pair(before, before, 100.0)
    agg = a.summarize([x] + [y] * 11)
    assert agg["drift"]["500"]["shift_at_least_target"] == 1
    assert agg["pass_both"] == 11 and agg["out_of_pass"] == 1
    assert x["change_in_effect_ppm"]["500"] < 0
    with pytest.raises(ValueError):
        a.summarize([y] * 11)
    with pytest.raises(ValueError):
        a.drift(slope(10), slope(-1))
    with pytest.raises(ValueError):
        a.drift(dict(status="other"), slope(1))
    with pytest.raises(ValueError):
        a.pair([slope(1)], before, 0.0)
