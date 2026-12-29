"""The public archive can be validated without the private run or a native build."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest


@pytest.fixture
def grade(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import grade_loads

    return grade_loads


def test_old_data_and_static_controls(grade):
    g = grade
    f = g.f
    plan = g.pinned(f.DRAWINGS, g.PLAN)
    kernels, prior = g.previous(plan)
    assert set(kernels) == {"contacts", "speed", "torque"}
    assert len(prior) == 48
    keys = list(g.all_keys())
    assert set(prior) == {k for k in keys if f.prior(k)}
    records = []
    for key in keys:
        if key in prior:
            records.extend(g.flatten(key, f.group(key, prior[key])))
    assert len(records) == 384
    for r in records:
        z = plan["drawings"][r["key"][1]]
        a = g.g.measure(r, f.settings(), z["moment_Da_A2"])
        assert a["passed"] == r["result"]["admissible"]
        assert a["ok"] == (a["passed"] and a["supply_eV"] <= 80)
    statuses = g.stiffness()
    assert set(statuses) == set(f.settings()["bodies"])
    assert statuses["intact"] == dict(status="unmeasured")
    assert statuses["reference"] == dict(status="met", retained=1.0)
    assert statuses["spring-ring"]["retained"] == pytest.approx(0.6153, abs=0.0001)


def test_full_grid_with_mocked_outcomes(grade, monkeypatch):
    g, f = grade, grade.f
    plan = g.pinned(f.DRAWINGS, g.PLAN)

    def fake(key, stored):
        return [dict(drive=d, start=s, result=dict(steps=31)) for d, s, _ in f.cases(*key[2:])]

    monkeypatch.setattr(f, "group", fake)
    kernels = dict(speed="x")
    batches = {k: f.group(k, None) for k in g.all_keys()}
    prior = {k: v for k, v in batches.items() if f.prior(k)}
    records = [r for k, v in batches.items() for r in g.flatten(k, v)]
    raw = f.c.encode(g.assemble(records, kernels))
    assert g.unpack(raw, kernels, prior) == records
    with pytest.raises(ValueError, match="headers"):
        g.unpack(raw, {}, prior)
    with pytest.raises(ValueError, match="Short"):
        g.check_records(records[:-1], prior)
    with pytest.raises(ValueError, match="Unexpected"):
        g.check_records(records + records[:1], prior)
    samples = g.samples(records, plan)
    assert len(samples) == 240
    assert sum(f.prior(s[4]["key"][:4]) for s in samples) == 12
    one = g.validate(records, plan, None)
    assert one["launches"] == 240 and one["steps"] == 240 * 31
    with pytest.raises(ValueError, match="Incomplete"):
        g.samples(records[1:], plan)
    with pytest.raises(ValueError, match="assignment"):
        g.check_records([records[1], records[0]] + records[2:], prior)
    monkeypatch.setattr(f.rows, "check", lambda *_: None)
    monkeypatch.setattr(f.rows, "launch", lambda *_: dict(steps=31))
    assert g.validate(records, plan, 1) == one
    monkeypatch.setattr(f.rows, "launch", lambda *_: dict(steps=32))
    with pytest.raises(ValueError, match="Different replay"):
        g.replay(samples[0])


def test_output_protection(tmp_path, grade, monkeypatch):
    import gzip

    g = grade
    path = tmp_path / "checks.gz"
    payload = gzip.compress(b"abcdef")
    g.store(path, payload)
    with pytest.raises(FileExistsError):
        g.store(path, payload)
    assert g.measurement_file(path) == b"abcdef"
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="link"):
        g.store(link, payload)
    with pytest.raises(ValueError, match="measurements"):
        g.measurement_file(link)
    monkeypatch.setattr(g, "LIMIT", 3)
    with pytest.raises(ValueError, match="measurements"):
        g.measurement_file(path)
    with pytest.raises(ValueError, match="Oversized"):
        g.unpack(b"abcd", {}, {})


def test_missing_raw_and_reassigned_keys(tmp_path, grade, monkeypatch):
    g = grade
    with pytest.raises(ValueError, match="Missing"):
        list(g.read_groups(tmp_path, {}, {}))
    d = tmp_path / "5fs"
    d.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="link"):
        list(g.read_groups(tmp_path, {}, {}))


def test_measured_results_when_published(grade):
    g = grade
    if not (g.SUMMARY.exists() or g.DEFAULT.exists()):
        pytest.skip("No released measurements yet")
    g.run(Namespace(data=g.DEFAULT, summary=g.SUMMARY, record=False, check=True))
