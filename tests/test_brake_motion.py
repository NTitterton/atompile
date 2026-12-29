"""Count completed trials and successes separately, without dropping failed runs."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import brake_motion

    return brake_motion


def result(w, share, passed):
    return dict(
        state="completed",
        passed=passed,
        delivered_eV=w,
        supplied_eV=w + 1.0,
        uniform_eV=w * (1 - share),
        variable_eV=w * share,
        variable_share=share,
        mean_torque_pN_nm=10.0,
        power_nW=10.0,
        torque_fraction=0.95,
    )


def test_ratio_of_sums(study):
    rows = [result(2.0, 0.5, True), result(8.0, 0.25, True), result(9.0, 0.5, False)]
    rows.append(study.row(dict(status="unseated", admissible=False), 3.0))
    a = study.aggregate(rows)
    assert a["attempts"] == 4 and a["complete"]["count"] == 3 and a["passed"]["count"] == 2
    assert a["failed"]["variable_share"] == 0.5
    assert a["passed"]["variable_share"] == pytest.approx(3 / 10)
    assert a["passed"]["uniform_fraction"] == pytest.approx(7 / 12)
    assert a["passed"]["work_fraction"] == pytest.approx(10 / 12)
    assert study.aggregate(rows[-1:])["complete"] is None
    with pytest.raises(ValueError, match="Incomplete"):
        study.motion(rows)
    with pytest.raises(ValueError, match="pass"):
        study.row(dict(status="slipped", admissible=True), 1.0)


def test_pairing(study):
    a = {1: result(9.0, 0.2, True), 2: result(8.0, 0.8, False)}
    b = {1: result(8.0, 0.3, True), 2: result(4.0, 0.5, True)}
    pairs = study.matched(a, b)
    assert pairs["both_completed"]["n"] == 2
    assert pairs["both_passed"]["n"] == 1
    assert pairs["both_completed"]["absolute"]["variable_share"][1] == pytest.approx(0.2)
    assert pairs["both_passed"]["absolute"]["variable_share"][1] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        study.matched(a, {2: b[2]})
