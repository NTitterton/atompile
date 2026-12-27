"""Energy spent and contact work on a paired panel with unequal failure counts."""

import numpy as np
import pytest

from nanollm.workshop import constant_results as scores


def result(load, paid, speeds=1.0, stored=0.0):
    if load is None:
        return dict(
            status="unseated",
            admissible=False,
            credit=0.0,
            steps=0,
            ideal_work_ev=5.0,
            failures=["unseated"],
        )
    return dict(
        admissible=True,
        credit=min(1.0, load / 5.0),
        positive_work_ev=paid,
        load_work_ev=load,
        work_vs_ideal=load / 5,
        delta_energy_ev=stored,
        steps=160,
        ideal_work_ev=5.0,
        throughput=speeds,
        failures=[],
        status="completed",
    )


def test_energy_needs_identical_passes():
    a, b, c = result(2, 4), result(3, 3, stored=-0.5), result(None, 0)
    x = scores.scores([[a, c, c, b], [a, c, a, c]])
    y = scores.scores([[b, b, b, a], [c, a, c, a]])
    assert x["complete"].sum() == 0
    assert y["complete"].sum() == 1
    changes = scores.transition(x["pass_rate"], y["pass_rate"])
    assert changes == dict(both=2, before_only=2, after_only=4, neither=0)
    i = np.array([[0, 1], [1, 1], [0, 0]])
    common = scores.common(x, y, i, [5, 95])
    assert common["change"]["draws"] == 2 and common["installations"] == 1
    assert common["left"] == common["right"]
    assert common["left"]["fraction"] == pytest.approx(5 / 7.5)
    assert common["left"]["work_vs_ideal"] == 0.5
    assert common["change"]["interval"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        scores.scores([[dict(c, credit=0.1), c, c, c]])
    with pytest.raises(ValueError):
        scores.scores([[a, b, c]])


def test_no_joint_pass():
    a, b = result(5, 5), result(None, 0)
    x = scores.scores([[a, b, a, b]])
    y = scores.scores([[b, a, b, a]])
    assert scores.common(x, y, np.zeros((10, 1), dtype=int), [5, 95])["change"] is None
    with pytest.raises(ValueError):
        scores.transition(x["pass_rate"], y["pass_rate"][:, :1])


def test_resample_by_installation():
    def build(rows):
        return [dict(result=r, steps=[], motion=[]) for r in rows]

    a, b = result(6, 7), result(None, 0)
    good, bad = [a] * 4, [b] * 4
    records = [
        dict(measurements=dict(trained=build(good), original=build(x), rule=build(bad)))
        for x in [good, bad]
    ]
    data, _ = scores.panel(
        records,
        dict.fromkeys(scores.motor.LABELS, np.ones((2, 4), bool)),
        dict(seed=318, percentiles=[5, 95], resamples=1024),
    )
    assert data["paired"]["trained-original"]["complete"]["interval"] == [0, 1]
    assert data["paired"]["trained-original"]["complete"]["delta"] == 0.5
    assert data["paired"]["trained-rule"]["common"]["starts"] == 0
    assert data["arms"]["original"]["from_prescribed"]["before_only"] == 4
    assert data["arms"]["original"]["credit"] == 0.5
    assert data["arms"]["trained"]["credit"] == 1.0
    assert data["arms"]["trained"]["successful"]["mean_work_vs_ideal"] == pytest.approx(1.2)
    assert data["arms"]["rule"]["successful"]["mean_speed"] is None


def test_sample_tables_and_offsets(monkeypatch):
    from pathlib import Path

    import pyarrow as pa

    from nanollm.rival import archive

    monkeypatch.syspath_prepend(str(Path("scripts/workshop").resolve()))
    import pack_torque as pkg

    path = pkg.ev.record_path(pkg.study.ROOT / "test", 0)
    if not path.exists():
        pytest.skip("Optional motion samples")
    row = pkg.league.restore(path)
    spec, builds, cases = pkg.study.plan("test")
    panels, measurements, motion = pkg.views("test", 0, row, builds, cases[0], 123)
    assert len(panels) == 3 and len(measurements) == 12
    for records, schema in (
        (panels, pkg.PANELS),
        (measurements, pkg.MEASUREMENTS),
        (motion, pkg.MOTION),
    ):
        assert pa.Table.from_pylist(records, schema=schema).to_pylist() == records
    seen = 0
    for i, r in enumerate(measurements):
        assert r["motion_start"] == 123 + seen and r["case"] == archive.CASES[i % 4]
        samples = motion[seen : seen + r["samples"]]
        if samples:
            assert samples[0]["step"] == 0 and samples[-1]["step"] == r["steps"]
            assert samples[-1]["load_work_ev"] == r["load_work_ev"]
        else:
            assert r["status"] == "unseated"
        seen += len(samples)
    assert seen == len(motion)
    assert all(p["id"] == "test.0000" for p in panels)
