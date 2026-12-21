"""Separate nominal, validation and final geometry and retain matched installation errors."""

import importlib
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pytest


@pytest.fixture
def t(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("idler_turns")


def menu(t):
    doc = {
        "choices": t.screen.choose(
            [(i, j, z, {k: 1.0 for k in t.screen.METHODS}) for i, j, z in t.screen.pairs()]
        )
    }
    return t.menu(t.protocol(), doc)


def result(trial, *, passed=False, value=0.0, failed=1, travel=32):
    return dict(
        trial=asdict(trial),
        result=dict(
            admissible=passed,
            credit=value if passed else 0.0,
            failures=[] if passed else ["a"] * failed,
            travel_pitches=[travel, -travel, travel],
            pitches=32,
        ),
    )


def test_distinct_validation_and_test_installations(t):
    cfg = t.protocol()
    valid = list(t.installs(cfg, "validation"))
    test = list(t.installs(cfg, "test"))
    assert len(set(test + valid)) == 48
    for name, rows, k in (("validation", valid, 1), ("test", test, 2)):
        assert rows == list(t.installs(cfg, name))
        counts = Counter((a, b.start) for a, b in rows)
        for j in (1, 3, 5, 7):
            assert [counts[c, j] for c in ("ordinary", "overload", "reverse")] == [2 * k, k, k]
        for label, r in rows:
            assert (r.load < 0) == r.cold == (label == "reverse")
            assert (r.pitch == 120) == (label == "overload")
            assert r.dx1 != r.dx2 and r.dz1 != r.dz2
            assert r.scale != 1.0
    with pytest.raises(ValueError):
        list(t.installs(cfg, "unknown"))


def test_no_access_to_later_choices(t):
    layouts = menu(t)
    cfg = t.protocol()
    history = {}
    nominal = t.expected(cfg, layouts, "nominal", history)
    assert len(nominal) == 65
    history["nominal"] = [
        result(q, passed=(q.setting in (4, 6, 9, 11) and q.gain == 1.3), value=0.9) for q in nominal
    ]
    c = t.next_options(cfg, layouts, "validation", history)
    assert c == [(0, 1.1), (9, 1.3), (6, 1.3), (11, 1.3), (4, 1.3)]
    valid = t.expected(cfg, layouts, "validation", history)
    assert len(valid) == 80
    history["validation"] = [
        result(q, passed=q.setting in (0, 6), value=1.0 if not q.setting else 0.5) for q in valid
    ]
    assert t.next_options(cfg, layouts, "test", history) == [(0, 1.1), (6, 1.3)]
    test = t.expected(cfg, layouts, "test", history)
    assert len(test) == 128
    for a, b in zip(test[::2], test[1::2], strict=True):
        assert a.setting == 0 and b.setting == 6
        assert a.request == b.request and a.dt == b.dt
    for a, b in zip(test[:64], test[64:], strict=True):
        assert a.dt == 0.005 and b.dt == 0.0025
        assert replace(a, dt=b.dt) == b
    with pytest.raises(ValueError):
        t.menu(cfg, dict(choices=[]))


def test_compare_failures(t):
    cfg = t.protocol()
    q = t.expected(cfg, menu(t), "nominal", {})[0]
    assert t.rank(result(q, failed=1, travel=20)) > t.rank(result(q, failed=2, travel=32))
    assert t.rank(result(q, failed=1, travel=36)) == t.rank(result(q, failed=1, travel=32))
    assert t.rank(result(q, failed=1, travel=16)) < t.rank(result(q, failed=1, travel=28))
    assert t.rank(result(q, passed=True, value=0.1)) > t.rank(result(q, failed=1))


def test_short_trial_retains_inputs_and_peak_contacts(t, tmp_path):
    if not all(
        p.exists()
        for p in (t.fi.LIBRARY, t.fields.parts.LIBRARY, t.fields.PARENT / "manifest.json")
    ):
        pytest.skip("Build contact kernels with the full AtomPile snapshot")
    stock = t.fields.Stock(t.fields.PARENT)
    cfg = t.protocol()
    first = t.expected(cfg, menu(t), "nominal", {})[0]
    q = replace(first, pitches=1)
    tasks = [q]
    plan = t.stage_plan(t.header({}), {}, tasks)
    data = t.collect(stock, tmp_path, "nominal", plan, tasks, 1)
    assert t.fingerprint(data) == t.fingerprint(
        t.collect(None, tmp_path, "nominal", plan, tasks, 1)
    )
    target = tmp_path / "complete.json"
    t.atomic_json(target, data)
    row = t.prior(target, plan, tasks)[0]
    assert row["contact"]["max_difference"] < 1e-8
    steps = [p["step"] for p in row["contact"]["poses"]]
    assert steps[0] == 0 and steps[-1] == 15000 and set(row["result"]["peak_steps"]) <= set(steps)
    report = importlib.import_module("idler_results")
    report.check(q, row, stock)
    assert report.flatten(row)["peak_reaction_nn"] == row["result"]["peak_reaction_nn"]
    for key in (
        "net_work_ev",
        "load_work_ev",
        "peak_reaction_nn",
        "peak_phase_teeth",
        "throughput",
    ):
        modified = dict(row, result=dict(row["result"], **{key: row["result"][key] + 0.05}))
        with pytest.raises(ValueError):
            report.check(q, modified)
    with pytest.raises(ValueError):
        report.check(q, dict(row, contact=dict(row["contact"], poses=row["contact"]["poses"][:-1])))
    row["result"]["credit"] = 2
    with pytest.raises(ValueError, match="Inconsistent"):
        t.matches(row, q)
    with pytest.raises(ValueError, match="Unexpected"):
        t.prior(target, plan, [replace(q, gain=1.4)])


def test_resample_is_paired(t):
    m = importlib.import_module("idler_results")
    cfg = t.protocol()
    a = list(t.schedule(cfg, menu(t), "test", [(0, 1.1), (1, 1.5)]))[:64]
    rows = [result(q, passed=(q.setting == 1), value=(0.2 if q.request.cold else 0.6)) for q in a]
    d = m.compare(rows, cfg)
    assert d["delta"] == pytest.approx(0.5)
    assert d["interval"] == pytest.approx([0.5, 0.5])
    assert d["pair_counts"] == {"selected": 32}
    assert d["common_delta"] is None
    with pytest.raises(ValueError, match="Unpaired"):
        m.compare([rows[0], result(replace(a[1], dt=0.0025)), *rows[2:]], cfg)
    with pytest.raises(ValueError, match="Repeated"):
        m.compare([*rows, rows[0]], cfg)


def test_paired_archive_preserves_every_failure(t):
    report = importlib.import_module("idler_results")
    folder = Path("reports")
    doc = report.analyze(t.RUNS, folder, folder, "test", True, None)
    assert doc["steps"] == 242_784_000 and doc["trials"] == 273
    assert doc["decision_changes"] == 7
    assert doc["validation"]["next"] == [[0, 1.5], [6, 1.2]]
    a, b = doc["test"].values()
    for entry, count in [(a, 9), (b, 6)]:
        assert entry["pair_counts"] == {"neither": 32 - count, "selected": count}
        assert entry["arms"][1]["delivery"] == entry["delta"]
        assert entry["common_delta"] is None
