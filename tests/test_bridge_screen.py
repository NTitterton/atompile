"""Validate bridge tie breaks, scoring, missing solves and cost accounting."""

import numpy as np
import pytest

from atompile import bridge_screen as study
from atompile.fetch import digest

s = study.s
b = s.b


def test_sample():
    ids = np.array([9, 1, 2, 3, 12, 5, 6, 11])
    m = (
        np.array(
            [
                [2, 8, 4, 9],
                [-5, 2, 4, -2],
                [3, 5, 4, 9],
                [7, 6, 1, 4],
                [8, 4, 4, 4],
                [3, 1, 4, 2],
                [2, 1, -1, 3],
                [-10] * 4,
            ]
        )
        * study.UNIT
    )
    ok = np.ones(8, bool)
    ok[-1] = False
    ranking = np.zeros((8, len(s.METHODS)), np.int64)
    ranking[2, s.METHODS.index("league")] = 1
    ranking[4, s.METHODS.index("league")] = 1
    direction = np.zeros((8, len(s.CHALLENGE)), np.int64)
    direction[:, s.CHALLENGE.index("league")] = m.argmin(1)
    inputs = ids, m, ranking, direction, ok
    v = study.sample(*inputs)
    assert v["groups"] == 2 and v["unresolved"] == 1 and v["available"] == 2
    assert v["best_mean_mdeg"] == 3.5
    top = v["designers"]["league"]
    assert top["mean_mdeg"] == 3.5 and top["regret_mdeg"] == 0 and top["optimal"] == 2
    assert top["in_band"] == 2
    other = v["designers"]["pair"]
    assert other["mean_mdeg"] == -2 and other["regret_mdeg"] == 5.5 and other["optimal"] == 0
    assert other["league_comparison"]["better"] == 2
    assert v["challengers"]["league"]["hit"] == 8
    assert v["challengers"]["league"]["hit_resolved"] == 7
    assert v["challengers"]["pair"]["missed_failure"] == 1
    assert v["challengers"]["pair"]["hit_resolved"] == 3
    ok[0] = False
    with pytest.raises(ValueError):
        study.sample(*inputs)
    ok[0] = True
    ids[0] = ids[1]
    with pytest.raises(ValueError):
        study.sample(*inputs)


def test_refine():
    ids = [7, 6, 5, 4, 3, 2, 1, 0]
    table = {k: dict(margin=n) for k, n in zip(ids, [None, -1, 5, -8, 5, 1, 0, 2], strict=True)}
    v = study.refine(ids, table)
    assert v["first"] == 7 and v["best"] == 5 and v["rank"] == 3
    assert v["resolved"] == 7 and v["in_band"] == 5
    assert study.refine(ids, {k: dict(margin=None) for k in ids})["best"] == 7
    with pytest.raises(ValueError):
        study.refine(ids[:-1], table)
    with pytest.raises(ValueError):
        study.refine(ids[:7] + [1], table)
    jobs = study.nominate(24, {key: v for key in s.METHODS})
    assert len(jobs) == 10
    assert jobs["league"] == "b24-0000007" and jobs["league-eight"] == "b24-0000005"
    assert "fixed-eight" not in jobs


def test_physical_targets():
    angles = {k + sign: 24.0 + i for i, k in enumerate(b.AXES) for sign in "+-"}
    f = dict(k_A2=[100.0] * 4, angles_mdeg=angles)
    job = dict(name="b16-0000042", carbon_sha256="f" * 64)
    row = study.record(f, job, None)
    assert row["axes"] == [-10 * study.UNIT] * 4
    assert row["margin"] is None
    row = study.record(f, job, [100.0, 200.0, 50.0, 100.0])
    assert row["axes"] == [k * study.UNIT for k in (4, -7.5, -10, 7)]
    assert row["margin"] == -12 * study.UNIT
    with pytest.raises(ValueError):
        study.record(f, job, [-1.0] * 4)


def test_sample_all():
    n = s.DRAW
    choices = {k: dict(accepted=list(range(8))) for k in s.METHODS}
    choices["sample"] = {"accepted": list(range(n))}
    plans = dict(
        choices=choices, forecasts={str(i): dict(scores=[i] * 17, axes=[0] * 16) for i in range(n)}
    )
    truth = {i: dict(axes=[i] * 4, margin=i, k_A2=[2.0] * 4) for i in range(n)}
    result = study.level_grade(20, plans, truth)
    assert result["solves"] == 1024 and result["selection"]["groups"] == 256
    assert result["selection"]["designers"]["fixed"]["optimal"] == 256
    assert result["force"]["pair-eight"] == "b20-0000007"
    del truth[1]
    with pytest.raises(ValueError):
        study.level_grade(20, plans, truth)


@pytest.mark.skipif(not s.PICKS.exists(), reason="Await locked eight-edit picks")
def test_tasks():
    _, _, jobs = study.inputs(digest(s.PICKS))
    assert 3072 <= len(jobs) <= 3480
    assert len({j["name"] for j in jobs}) == len(jobs)


@pytest.mark.skipif(not study.REPORT.exists(), reason="Await signed spring checks")
def test_scores():
    r, _ = study.locked(digest(study.REPORT))
    assert 3 <= len(r["force_jobs"]) <= 30
    assert r["primary"] == r["by_carbon"]["24"]["force"]["league"]
    assert sum(k["solves"] for k in r["by_carbon"].values()) == r["total"]
