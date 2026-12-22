"""Exercise the paired analysis and the physical swaps without reading held-out results."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.gears import joint
from nanollm.gears import joint_trials as trial


@pytest.fixture()
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import joint_results

    return joint_results


def test_bootstrap_preserves_paired_cells(script):
    groups = [(0, 1), (0, 2), (0, 1), (2, 2), (0, 1)]
    cfg = joint.settings()["primary"]
    x = script.paired_draws(groups, cfg)
    assert x.shape == (8192, len(groups))
    np.testing.assert_array_equal(x, script.paired_draws(groups, cfg))
    for i, g in enumerate(groups):
        assert set(x[:, i]) == {j for j, q in enumerate(groups) if q == g}
    values = script.contrast([0.2, -0.1, 0.2, 0, 0.2], x, cfg)
    assert values == dict(delta=0.1, interval=[0.1, 0.1], better=3, worse=1, tied=1)
    with pytest.raises(ValueError, match="paired"):
        script.contrast([0.2], x, cfg)


def test_launch_credit_failures_and_profiles(script):
    choices = [(0, "000"), (2, "101")]
    credit = np.array([[0.4, 0.4, 0.4, 0.4], [0.8, 0.8, 0, 0]])
    passed = credit > 0
    table = [[dict(status="completed", failed=[] if ok else ["force"]) for ok in r] for r in passed]
    e = script.Entry(choices, credit, passed, table)
    a = e.profile()
    assert a["means"]["utility"] == 0.3
    assert a["means"]["delivery"] == 0.4
    assert a["complete"] == 1 and a["passed"] == 6
    assert a["failures"] == {"force": 2}
    assert a["distribution"] == [0, 0, 1, 0, 1]
    cfg = joint.settings()["primary"]
    comp = script.compare(e, e, script.paired_draws([(1, 3), (1, 3)], cfg), cfg)
    assert comp["same_decisions"] == comp["utility"]["tied"] == 2
    assert comp["shared_passes"] == 6
    assert comp["utility"]["interval"] == [0, 0]


def labels(v):
    return dict(
        results={
            k: dict(
                status="completed",
                admissible=bool(v),
                failed=[] if v else ["support"],
                credit=v,
            )
            for k in trial.jm.ta.CASES
        }
    )


def test_swaps_keep_the_right_position_and_proposal(script):
    study = joint.settings()
    q = trial.jm.questions()[0][:2]
    book = [
        dict(codes=list(trial.jm.ta.CODES[:15]), best=[[0, "111"], [3, "111"], [14, "111"]])
        for _ in q
    ]
    lock = {
        r["id"]: {
            label: {c: 0 if c == "intact" else library[1] for c in study["controls"]}
            for label, library in joint.LIBRARIES.items()
        }
        for r in q
    }
    jobs = [(i, m, c) for i in range(2) for m, c in trial.choices(book[i], 1)]
    p = SimpleNamespace(
        records=q, indices=[0, 1], proposals=book, jobs=jobs, stage="test", dt=0.005
    )
    raw = {key: labels(0.0) for key in jobs}
    raw[0, 1, book[0]["codes"][1]] = labels(0.5)
    raw[0, 1, book[0]["codes"][0]] = labels(0.8)
    raw[1, 7, book[1]["codes"][7]] = labels(0.4)
    raw[1, 3, "111"] = labels(0.9)
    entries, limits = script.order(p, raw, study, lock)
    assert limits["suggested"]["feasible"] == 2
    assert limits["matched"]["feasible"] == 0
    assert entries["suggested.hindsight"].choices[1] == (7, book[1]["codes"][7])
    assert entries["restore_mount"].profile()["means"]["delivery"] == 0.4
    assert entries["restore_teeth"].profile()["means"]["delivery"] == 0
    assert entries["best_suggested"].profile()["means"]["delivery"] == 0.45
    assert len(script.csv_text([(p, entries)]).splitlines()) == 1 + 2 * 23
    assert script.assessments(entries, script.strata(p), study)["primary"]["delta"] == 0.25
    smaller = SimpleNamespace(
        stage="refine", indices=[0], dt=0.0025, jobs=[k for k in jobs if k[0] == 0]
    )
    fine = {k: raw[k] for k in smaller.jobs}
    fine[0, 0, "111"] = labels(0.8)
    detail = script.sensitivity((p, raw), (smaller, fine))
    assert detail["flips"] == 4 and detail["absolute_score_gap"]["max"] == 0.8
    assert len(detail["changed"]) == 4
    smaller.jobs.pop()
    with pytest.raises(ValueError, match="refined"):
        script.sensitivity((p, raw), (smaller, fine))
