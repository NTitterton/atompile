"""Recovery uses both selection stages, including absent and duplicate designs."""

import numpy as np
import pytest
from test_permanent import selected  # noqa: F401

from atompile.fetch import digest
from nanollm.gears.tournament import save
from nanollm.rival import evaluation as ev
from nanollm.rival import results
from nanollm.workshop import permanent as study
from nanollm.workshop import permanent_results as metrics


def group(*grades):
    rows = []
    for x in grades:
        passed = bool(x)
        rows.append(
            dict(
                admissible=passed,
                credit=x,
                load_work_ev=x,
                positive_work_ev=1.0,
                status="completed",
                failed=[] if passed else ["clearance"],
            )
        )
    return rows


def test_separate_efficiency_and_coverage():
    left = results.scores([[group(0.5, 0.7, 0.0, 0.0)], [group(0.5, 0.5, 0.5, 0.5)]])
    right = results.scores([[group(0.4, 0.0, 0.6, 0.0)], [group(0.5, 0.5, 0.5, 0.5)]])
    test = metrics.paired_performance(left, right, np.array([[0, 0], [1, 1], [1, 0]]), [0, 100])
    assert test["mean_credit_change"] == pytest.approx(
        dict(shared=0.1 / 8, left_only=0.7 / 8, right_only=-0.6 / 8)
    )
    assert test["common"]["observations"] == 5
    assert test["score"]["delta"] == pytest.approx(0.2 / 16)
    assert test["score"]["interval"] == pytest.approx([0.0, 0.2 / 8])
    assert test["complete"]["delta"] == 0
    with pytest.raises(ValueError, match="fixed design"):
        metrics.panel([], {"experiment": {"groups": {}}})


def test_select_once_and_recover_all_panels(tmp_path, selected):  # noqa: F811
    path = tmp_path / "choice.json"
    save(path, selected)
    for stage in study.PANELS:
        spec = study.panel(stage, selected)
        ev.assess(study.directory(tmp_path, stage), stage, spec, 2)
    checks = metrics.measure(tmp_path, path, digest(path))
    assert checks["primary"]["interval"] == [0.0, 0.0]
    assert checks["primary"]["installations"] == 2
    assert checks["stability"]["refine"]["first"]["launches"] == 8
    assert checks["test_launches"] < 2 * 9 * 4 * 4
    assert checks["panels"]["test"]["averages"]["trained"]["observations"] == 8
    assert checks["panels"]["test"]["paired"]["trained-rule"]["common"]["left"]["average"] is None
    ev.record_path(study.directory(tmp_path, "endurance") / "endurance", 0).unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        metrics.measure(tmp_path, path, digest(path))
