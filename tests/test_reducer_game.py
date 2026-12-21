"""Validate the load information, exposure to starts and pure and mixed selection rules."""

import importlib
from collections import Counter
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("reducer_policy")


def test_development_exposures_and_reuse(study):
    m = study.match
    c = m.setup()
    fixed = list(m.policies(c, "fixed"))
    scheduled = list(m.policies(c, "scheduled"))
    assert set(fixed) < set(scheduled) and tuple(c["benchmark"]) in fixed
    assert len({p[:5] for p in fixed}) == 24
    assert all(p[5] == p[6] == p[7] for p in fixed)
    assert all(p[3:5] in ((100, 0.3), (30, 0.7)) for p in scheduled)
    jobs = list(m.schedule(c, "development", fixed))
    keys = [m.signed(t) for t in jobs]
    assert len(jobs) == len(set(keys)) == 864
    assert list(m.schedule(c, "development", scheduled)) == jobs
    prior = set(m.signed(t) for t in m.drive.schedules(m.drive.configuration(), "calibration"))
    assert len(prior & set(keys)) == 54
    rows = []
    for (k, z, g), i, t in jobs:
        row = m.drive.schedule_record(((k, z, g), i, t))
        row["run"] = dict(admissible=i != 7, delivery_fraction=g / 2 if i != 7 else None)
        rows.append(row)
    p = (*fixed[0][:5], 1.2, 1.4, 1.5)
    expected = [[0.6] * 5 + [0.7] * 2 + [0.0, 0.75]]
    assert study.build_table(c, "development", dict(rows=rows), [p]) == expected
    with pytest.raises(ValueError, match="Repeated"):
        m.index(dict(rows=rows + [rows[0]]))
    with pytest.raises(ValueError, match="Final"):
        study.build_table(c, "test", dict(rows=rows), [p])


def test_policy_sees_load_only(study):
    m = study.match
    c = m.setup()
    sample = (*c["benchmark"][:5], 1.3, 1.2, 1.5)
    used = set()
    for phase, count in zip(m.PHASES, (9, 17, 33, 4), strict=True):
        frames = m.frames(c, phase)
        assert len(frames) == count
        keys = set()
        for i, t in frames.items():
            disturbed = replace(t, start=3, dx=0.12, dz=-0.23, scale=0.995)
            gain = {"mount": 1.3, "nominal": 1.3, "overload": 1.2, "reverse": 1.5}[t.condition]
            assert m.action(c, sample, t) == m.action(c, sample, disturbed) == (*sample[:5], gain)
            if i:
                keys.add((t.start, t.dx, t.dz, t.scale))
        assert len(keys) == count - 1
        if phase != "duration":
            assert not (used & keys)
            used |= keys
        else:
            assert keys.issubset(used)
    trials = list(m.schedule(c, "test", [sample, sample]))
    assert len(trials) == 66
    assert Counter(t.condition for _, _, t in trials) == {
        "mount": 32,
        "overload": 16,
        "reverse": 16,
        "nominal": 2,
    }
    for setting, i, t in trials:
        q = t.request()
        assert q.dt_ps in (0.005, 0.0025)
        assert q.loads == ((1620, 1944, -1620)[sample[5:].index(setting[2])],)
        assert t.pitches == 32 and t.design.gain == setting[2]
        if i in c["duration"]["indices"]:
            long = next(
                x for _, j, x in m.schedule(c, "duration", [sample]) if j == i and x.dt == t.dt
            )
            assert replace(long, pitches=32) == t


def test_two_designs_can_cover_each_others_failures(study):
    menu = [(4,), (3,), (2,), (1,)]
    table = [
        [1.0] * 3 + [0.0] * 3 + [0.5] * 3,
        [0.0] * 3 + [1.0] * 3 + [0.5] * 3,
        [0.1] * 9,
        [0.1] * 9,
    ]
    matrix = study.payoffs(table)
    assert matrix.shape == (4, 84)
    assert list(combinations(range(9), 3)) == list(study.TRIPLES)
    for j, subset in enumerate(study.TRIPLES):
        for i, scores in enumerate(table):
            local = sum(scores[k] for k in subset) / 3
            assert matrix[i, j] == pytest.approx((local + np.mean(scores)) / 2)
    choices, report = study.solve(dict(rounds=256, rate=1), menu, table)
    assert choices == [[3], [4], [1]]
    assert report["unique_profiles"] == 3
    assert report["exact"] == pytest.approx(0.5)
    assert report["held_by_pure"] == pytest.approx(0.25)
    last = report["curve"][-1]
    assert last["lower"] <= 0.5 + 1e-10 and last["upper"] > 0.5 - 1e-10
    assert last["gap"] < 0.01
    for invalid in ([], [table[0][:-1]], [[np.nan] * 9], [[-1] * 9], [[1.02] * 9]):
        with pytest.raises(ValueError):
            study.payoffs(invalid)


def test_validation_uses_worst_six_including_nominal(study):
    menu = [(3,), (2,), (1,)]
    strong = [0.54] * 17
    fragile = [0.0] * 6 + [1.0] * 11
    winner, report = study.compare(menu, [fragile, strong, strong])
    assert winner == [[1]]
    assert report[0]["worst"] == list(range(6))
    assert report[0]["mean"] > report[1]["mean"]
    assert report[0]["score"] == pytest.approx(11 / 34)
    with pytest.raises(ValueError):
        study.compare(menu, [strong, strong[:-1], strong])
    with pytest.raises(ValueError):
        study.rank([float("inf")], 1)


def test_paired_results_share_simulations_and_exclude_nominal(study):
    report = importlib.import_module("reducer_report")
    m = study.match
    cfg = m.setup()
    labels = dict.fromkeys(report.ROLES, cfg["benchmark"])
    labels["scheduled"] = [*cfg["benchmark"][:6], 1.5, 1.2]
    jobs = list(m.schedule(cfg, "test", labels.values()))
    rows = []
    for setting, i, t in jobs:
        good = t.design.gain > 1.4 or i == 0
        samples = dict.fromkeys(m.audit.METRICS, 1.0)
        samples["delivery_fraction"] = 0.7
        run = dict(
            **samples,
            admissible=good,
            credit=0.5 if good else 0.0,
            status="completed",
            failures=[] if good else ["support"],
            steps=100,
        )
        rows.append(dict(**m.drive.schedule_record((setting, i, t)), run=run))
    data = dict(rows=rows, plan=dict(reused=[]))
    links, results = report.connect(cfg, labels, data, "test")
    assert len(links) == len(rows) == 98
    assert sum(len(a) for a in links.values()) == 3 * 66
    d = report.compare(cfg, results)
    sample = d["steps"]["0.005"]
    assert sample["nominal"]["scheduled"]["passed"] == 1
    assert sample["arms"]["scheduled"]["passed"] == 8
    assert sample["arms"]["original"]["passed"] == 0
    pair = sample["contrasts"]["scheduled_minus_fixed"]
    assert pair["difference"] == pytest.approx(0.7 / 4)
    assert pair["interval"] == pytest.approx([0.7 / 4] * 2)
    assert pair["gained"] == 8 and pair["lost"] == 0 and pair["common"] == 0
    assert d["refined_minus_primary"]["scheduled"]["difference"] == 0
    key = next(iter(links))
    data["plan"]["reused"] = [key]
    with pytest.raises(ValueError, match="Mismatched"):
        report.distinct(data, dict(rows=[]))
    assert report.distinct(data, dict(rows=rows[:1]))["fresh_steps"] == 9700


def test_read_game_checks_compact_rows(study):
    flat = importlib.import_module("reducer_replay")
    m = study.match
    cfg = m.setup()
    menu = [cfg["benchmark"]]
    rows = []
    for setting, i, t in m.schedule(cfg, "development", menu):
        rows.append(
            dict(
                stage="development",
                index=str(i),
                task_sha256=m.signed((setting, i, t)),
                nominal_span_angstrom=str(t.design.span),
                nominal_axial_angstrom=str(t.design.axial),
                stagger_teeth=str(t.design.stagger),
                stiffness_n_m=str(setting[0]),
                damping_ratio=str(setting[1]),
                gain=str(setting[2]),
                condition=t.condition,
                load_pn_nm=str(t.request().loads[0]),
                dt_ps=str(t.dt),
                status="completed",
                admissible="True",
                failures="",
                positive_work_ev="3",
                delta_energy_ev="-1",
                load_work_ev="3",
                delivery_with_failures="0.75",
                delivery_fraction="0.75",
            )
        )
    data = flat.records(cfg, "development", menu, rows)
    assert study.build_table(cfg, "development", data, menu) == [[0.75] * 9]
    with pytest.raises(ValueError, match="Invalid delivery"):
        flat.records(cfg, "development", menu, [dict(rows[0], delta_energy_ev="0"), *rows[1:]])
    with pytest.raises(ValueError, match="scored nonzero"):
        flat.records(
            cfg,
            "development",
            menu,
            [dict(rows[0], admissible="False", failures="phase"), *rows[1:]],
        )
    with pytest.raises(ValueError, match="Cannot optimize"):
        flat.records(cfg, "duration", menu, rows)
