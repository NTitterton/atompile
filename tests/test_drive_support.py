"""The B fixture and disturbances are fixed before choosing any new support."""

import importlib
import json
from collections import Counter
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("drive_support")


def test_all_45_settings_use_the_existing_installations(study):
    cfg = study.configuration()
    assert (
        cfg["snapshot"]
        == json.loads(Path("reports/snapshots.json").read_bytes())["snapshots"]["atompile"][
            "sha256"
        ]
    )
    tasks = list(study.schedules(cfg, "calibration"))
    assert len(tasks) == 45 * 9
    assert len(set(study.mesh(cfg))) == 45
    assert tuple(cfg["original"]) in study.mesh(cfg)
    for t in study.fw.comparison():
        if t.name == "B" and t.wheel == "S32":
            assert study.familiar(cfg)[t.setup] == replace(t, dt=0.01)
    for setting, i, t in tasks:
        assert t.request().support_nn == 8 and t.setup == i
        assert t.dt == 0.01 and t.pitches == 32
        assert t.design == replace(study.fw.CASES["B"], gain=setting[2])


def test_challenger_is_strongest_triple_and_ties_are_deterministic(study):
    cfg = study.configuration()
    grid = study.mesh(cfg)
    scores = {s: [0.15] * 9 for s in grid}
    q, _ = study.select(cfg, scores)
    assert q["robust"] == q["mean"] == [30, 0.1, 1]
    scores[grid[20]] = [0.9] * 7 + [0.0, 0.0]
    scores[grid[32]] = [0.6] * 9
    picks, ranks = study.select(cfg, scores)
    assert picks["robust"] == list(grid[32]) and picks["mean"] == list(grid[20])
    assert picks["gain_only"] == [100, 0.3, grid[32][2]]
    assert picks["support_only"] == [*grid[32][:2], 1.4]
    for r in ranks:
        v = scores[tuple(r["setting"])]
        assert r["adversary"] == pytest.approx(min(np.mean(x) for x in combinations(v, 3)))
        assert r["robust"] == pytest.approx((np.mean(v) + r["adversary"]) / 2)
    scores.pop(grid[0])
    with pytest.raises(ValueError):
        study.select(cfg, scores)
    with pytest.raises(ValueError):
        study.ranking([0.5] * 8)
    assert study.value(dict(admissible=False, delivery_fraction=0.99)) == 0


def test_fresh_slots_fine_steps_and_three_turns(study):
    cfg = study.configuration()
    choice = dict(
        robust=[300, 0.1, 1.2],
        original=cfg["original"],
        mean=[300, 0.1, 1.2],
        gain_only=[100, 0.3, 1.2],
        support_only=[300, 0.1, 1.4],
    )
    single = list(study.schedules(cfg, "evaluation", choice))
    long = list(study.schedules(cfg, "duration", choice))
    assert len(single) == 4 * 32 * 2 and len(long) == 2 * 4 * 3
    refs = list(study.fresh(cfg))
    assert Counter(t.condition for t in refs) == {"mount": 16, "overload": 8, "reverse": 8}

    def setup(t):
        return t.start, t.dx, t.dz, t.scale

    earlier = {setup(t) for t in study.familiar(cfg)}
    later = {setup(t) for t in refs}
    assert not earlier.intersection(later) and len(later) == 32
    for setting, i, t in [*single, *long]:
        q = t.request()
        assert t.name == "B" and t.wheel == "S32"
        assert t.design == replace(study.fw.CASES["B"], gain=setting[2])
        assert q.support_nn == 8 and q.dt_ps == t.dt
        assert q.loads[0] == dict(overload=1944, reverse=-1620).get(t.condition, 1620)
        assert q.pitch_ps == (120 if t.condition == "overload" else 150)
        assert setup(t) == setup(refs[i - 1] if i else study.familiar(cfg)[0])
    assert {i for _, i, _ in long} == {0, 1, 5, 7}
    assert max(t.pitches * t.request().pitch_ps / t.dt for s, i, t in long) == 5760000
    assert max(t.pitches * t.request().pitch_ps / t.dt for s, i, t in single) == 1920000


def test_fresh_pairing_and_conditional_ranges(study):
    report = importlib.import_module("support_report")
    cfg = study.configuration()
    kinds = [t.condition for t in study.fresh(cfg)]

    def sample(x):
        d = {k: 0.0 for k in report.METRICS}
        d.update(
            delivery_fraction=x,
            credit=x,
            admissible=bool(x),
            status="completed",
            failures=[] if x else ["support"],
        )
        return d

    b = [sample(0.5) for _ in kinds]
    x = [sample(dict(mount=1.0, overload=0.0, reverse=0.5)[k]) for k in kinds]
    delta = report.paired(x, b)
    # Every resample has the same condition counts. Pooling before sampling would fail this.
    assert report.bootstrap(cfg, x, b, kinds) == [0.125, 0.125]
    assert delta["difference"] == 0.125 and delta["common"] == 24 and delta["lost"] == 8
    assert delta["left_common"]["delivery_fraction"] == pytest.approx(5 / 6)
    a = report.summary(x)
    assert a["failures"] == {"support": 8} and a["score"] == 0.625 and a["passed"] == 24
    with pytest.raises(ValueError, match="frequencies"):
        report.bootstrap(cfg, x, b, ["mount"] * 32)
    with pytest.raises(ValueError, match="Mismatched"):
        report.paired(x, b[:-1])


def test_long_run_peak_boundaries(study):
    report = importlib.import_module("support_report")
    records = [
        dict(
            interval=i + 1,
            samples=10 + int(i == 2),
            over_limit=int(i == 2),
            peak_reaction_nn=7 + i,
            support="input",
            step_at_peak=10 * i + 1,
            time_ps=(10 * i + 1) * 0.01,
            max_abs_contact_delta=1e-11,
        )
        for i in range(3)
    ]
    r = dict(run=dict(status="completed", steps=30, peak_reaction_nn=9, dt_ps=0.01), peaks=records)
    assert report.peaks(r) == records
    for field, value in (
        ("step_at_peak", 10),
        ("peak_reaction_nn", 10),
        ("samples", 11),
        ("over_limit", 1),
        ("support", "other"),
    ):
        row = dict(r, peaks=[dict(records[0], **{field: value}), *records[1:]])
        with pytest.raises(ValueError):
            report.peaks(row)
