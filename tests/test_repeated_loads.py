"""Order matters in a path. A missing release must not turn into a zero shift."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from atompile import repeated_loads as a


def rules():
    return json.loads(Path("configs/load-sequences.json").read_bytes())


def test_schedule():
    assert len(a.PLANS) == len(set(a.PLANS.values())) == 18
    assert a.COUNTS["cycles"] == dict(descending=144, ascending=144)
    assert a.COUNTS["loads"] == dict(steady=96)
    assert sum(a.LIMITS.values()) == 792
    assert list(a.ROLES) == rules()["order"]
    assert a.seq.schedule("descending") == a.seq.schedule("ascending")[::-1]
    assert a.seq.torque("low", "37+") == 875 and a.seq.torque("high", "04-") == -1265
    data = dict(
        zero={},
        steps=[
            dict(level="high", axis="04-", pulse=dict(record={"state_sha256": "abc"}, release={})),
            dict(level="low", axis="37+", pulse=dict(record=None, release=None)),
        ],
    )
    assert [(folder, phase, name) for folder, phase, name, _ in a.sequence(data)] == [
        ("start", "zero", "zero.bin"),
        ("cycle-01", "load", "-1265.bin"),
        ("cycle-01", "release", "-1265.off.bin"),
        ("cycle-02", "load", "875.bin"),
    ]
    with pytest.raises(ValueError):
        list(a.cycles(None, "random"))
    with pytest.raises(ValueError):
        list(a.trials(None, "high", {}))


def test_unfinished_path(monkeypatch):
    data = rules()
    records = []
    for role in a.ROLES:
        gear = data["gears"][role]
        r = dict(role=role, gear=gear, mode="descending", zero=dict(record={}), steps=[])
        records.append(
            dict(
                study="descending",
                level=role,
                gear=gear,
                first_state=len(records),
                pair_mDa=5,
                saved=1,
                record_json=a.canonical(r),
            )
        )
    assert records[0]["gear"] == records[1]["gear"]
    monkeypatch.setattr(a.joined, "rows", lambda *args: iter(records))
    monkeypatch.setattr(
        a, "profiles", lambda d: {k: dict(mass_mDa=5) for k in data["gears"].values()}
    )
    db = SimpleNamespace(counts=dict(states=dict(descending=6)))

    def read():
        return list(a.trials(db, "descending", dict(history=data)))

    assert read() == records
    for field, value in (
        ("study", "ascending"),
        ("level", "prepared"),
        ("gear", "reference"),
        ("first_state", 1),
        ("saved", 2),
        ("pair_mDa", 10),
        ("record_json", records[1]["record_json"]),
    ):
        old = records[0][field]
        records[0][field] = value
        with pytest.raises(ValueError):
            read()
        records[0][field] = old
    db.counts["states"]["descending"] += 1
    with pytest.raises(ValueError, match="Unassigned"):
        read()


def test_missing_states():
    with pytest.raises(ValueError):
        list(a.points(None, dict(study="stale"), stock={}, docs={}))
    with pytest.raises(ValueError):
        list(a.path_points(dict(gear="first"), dict(gear="second"), [], {}))


def test_cycle_columns():
    schedule = a.seq.schedule("descending")
    baseline = {}
    output = {}
    for role, gear in zip(a.ROLES, [rules()["gears"][k] for k in a.ROLES], strict=True):
        rows = []
        for i, (level, axis) in enumerate(schedule):
            rows.append(
                dict(
                    level=level,
                    axis=axis,
                    attempted=i < 2,
                    resolved=i == 0,
                    local=i == 0,
                    cumulative=dict(max_A=0.013, change_eV=2e-8, within=False) if i == 0 else None,
                    passed=False,
                    returned=i == 0,
                    actual_pN_nm=-1261.0 if not i else None,
                    deflection_mdeg=23.0 if not i else None,
                    return_A=0.003 if not i else None,
                )
            )
        baseline[role] = (None, {pair: dict(passed=True) for pair in schedule})
        output[role] = dict(gear=gear, paths=dict(descending=dict(points=rows)))
    rows = list(a.cycles_table({}, "descending", dict(results=output), baseline))
    assert len(rows) == 144 and rows[0]["drift_A"] == 0.013
    assert rows[0]["torque_pN_nm"] == -1265
    assert rows[0]["local"] and not rows[0]["passed"] and rows[0]["independent"]
    assert rows[1]["attempted"] and not rows[1]["resolved"] and not rows[2]["attempted"]
    assert all(
        rows[i][k] is None
        for i in (1, 2)
        for k in ("drift_A", "within", "actual_pN_nm", "energy_change_eV")
    )
    assert rows[23]["index"] == 24 and rows[24]["index"] == 1
