"""Reject swapped patterned fixtures, old results and inconsistent repeated torque panels."""

from copy import deepcopy

import pytest

from scripts.workshop import crossed_loads as c


def test_plan_and_reject_swapped_patterns():
    plan = c.op.cycles.s.validate(c.plan.PLAN, c.PLAN)
    assert c.digest(c.plan.PLAN) == c.PLAN
    for name, (_, pat) in c.score.SCHEDULE.items():
        assert c.fields(plan, name) == plan["fixtures"][pat]["fields"]
    assert c.fields(plan, "ring-94-indexed") != c.fields(plan, "ring-94-uniform")
    plan["profiles"]["ring-94-indexed"] = plan["profiles"]["ring-94-uniform"]
    with pytest.raises(ValueError, match="profile"):
        c.fields(plan, "ring-94-indexed")


def test_incomplete_and_inconsistent(tmp_path, monkeypatch):
    plan = c.plan.read(c.plan.PLAN)
    with pytest.raises(ValueError, match="middle"):
        c.collect(tmp_path, plan)
    top = tmp_path / c.LEVEL
    top.mkdir()
    with pytest.raises(ValueError, match="traversal"):
        c.collect(tmp_path, plan)
    (top / "plan.sha256").write_bytes(c.PLAN.encode())
    for run in ("first", "second"):
        for name in c.score.NAMES:
            (top / run / name).mkdir(parents=True)

    def placeholder(folder, pin, name, level, n, count):
        assert pin == c.PLAN and level == "middle" and n == 1070
        assert count == plan["drawings"][name]["follower_atoms"]
        return dict(identity=name, run=folder.parent.name)

    monkeypatch.setattr(c.static, "read", placeholder)
    with pytest.raises(ValueError, match="Different repeat"):
        c.collect(tmp_path, plan)
    (top / "second" / "extra").mkdir()
    with pytest.raises(ValueError, match="six"):
        c.collect(tmp_path, plan)


def test_stopped_and_misassigned_trials(tmp_path, monkeypatch):
    plan = c.plan.read(c.plan.PLAN)
    with pytest.raises(ValueError, match="Incomplete"):
        c.evaluate(plan, {})
    rows = {
        name: dict(
            plan=c.PLAN,
            name=name,
            level=c.LEVEL,
            magnitude=1070,
            zero=c.op.early.stopped("No equilibrium"),
            loads={
                c.static.a.key(k, s): dict(**c.op.early.stopped("No common zero"), release=None)
                for k, s in c.static.a.AXES
            },
        )
        for name in c.score.NAMES
    }
    monkeypatch.setattr(c, "RAW", tmp_path / "synthetic.json.gz")
    c.op.archive(c.RAW, rows, True)
    out = c.evaluate(plan, rows)
    assert all(
        r["valid"] == 0 and r["returned"] == 0 and not r["passed"] for r in out["results"].values()
    )
    for field, value in (
        ("plan", "a" * 64),
        ("name", "reference"),
        ("level", "high"),
        ("magnitude", 1065),
    ):
        bad = deepcopy(rows)
        bad["free-92-indexed"][field] = value
        with pytest.raises(ValueError):
            c.evaluate(plan, bad)


def test_published_record():
    if not c.OUT.is_file() or not c.plan.f.parts.REFERENCE.is_file():
        pytest.skip("Need complete crossed static measurements")
    out = c.pack("check", None, None)
    assert out["nominal_pN_nm"] == 1070
    assert out["plan"] == c.PLAN
    assert set(out["results"]) == set(c.score.NAMES)
    assert all(len(q["directions"]) == 8 for q in out["results"].values())
