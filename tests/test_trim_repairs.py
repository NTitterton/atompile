"""Keep physical measurements, candidate forecasts and policy nominations distinct."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from atompile import trim_repairs as t
from atompile.fetch import digest


def before_measurements():
    d, pins = {}, {}
    for key, name in t.PLANS.items():
        if key == "loads":
            break
        path = (
            Path("configs", name[6:] + ".json")
            if name.startswith("rules-")
            else Path("reports", name + ".json")
        )
        d[key] = json.loads(path.read_bytes())
        pins[key] = digest(path)
    t.check(d, pins, partial=True)
    return d, pins


def test_choices_are_keyed_to_original_carbons():
    d, pins = before_measurements()
    rows = list(t.options(d))
    assert len(rows) == 247 and sum(bool(r["methods"]) for r in rows) == 7
    assert {r["measured"] for r in rows if r["measured"]} == set(t.selected(d))
    assert sum(len(r["methods"]) for r in rows) == 10
    assert sum(r["forecast_mdeg"] >= 0 for r in rows if r["forecast_mdeg"] is not None) == 3
    for r in rows:
        ids = set(d["plan"]["drawings"][r["parent"]]["removed"])
        assert set(r["fill"]) <= ids and not set(r["remove"]) & ids
        assert r["carbon_sha256"] == t.grid.e.stamp(
            sorted(ids.difference(r["fill"]).union(r["remove"]))
        )
    with pytest.raises(ValueError, match="frozen"):
        t.check(d, dict(pins, menu=pins["picks"]), partial=True)
    d["picks"]["choices"]["both-34"]["net_ppm"][3] += 1
    with pytest.raises(ValueError, match="choices"):
        t.check(d, pins, partial=True)


def test_unresolved_spring_reuses_profile_without_claiming_a_prediction():
    d, _ = before_measurements()
    profile = t.assignments(d, "repairs")
    assert set(profile) == set(t.selected(d))
    key = "both-34-042"
    assert not profile[key]["fallback"]
    d["menu"]["cases"]["both-34"]["children"][42]["k_A2"] = None
    changed = t.assignments(d, "repairs")
    assert changed[key]["fallback"]
    assert changed[key]["estimates"] == d["plan"]["profiles"]["both-34"]["estimates"]
    grade = dict(
        mass_mDa=1, successes=8, valid=8, returned=8, passed=True, predicted=True, margin_mdeg=0.05
    )
    hits = dict(trims={"a": grade}, repairs={key: dict(grade, fallback=True)})
    trim, repair = t.compliance_rows(hits, ["a"])
    assert trim["motion"] and trim["predicted"]
    assert not repair["motion"] and repair["predicted"] is None


def test_table_manifest_rejects_incomplete_fractional_or_unbounded_panels(monkeypatch):
    for n in (0, 1, 2.5, 14, True):
        with pytest.raises(ValueError):
            t.counts(n)
    data = dict(t.counts(3), states=dict(trims=221, repairs=119))
    mock = SimpleNamespace(counts=data)
    monkeypatch.setattr(t.joined, "Snapshot", lambda path, sha256: mock)
    assert t.evidence(sha256="1" * 64) == mock
    with pytest.raises(ValueError):
        t.evidence(sha256="bad")
    for section, name in (
        ("states", "repairs"),
        ("launches", "trims"),
        ("scores", "middle"),
        ("loads", "trims"),
    ):
        data[section][name] += 1
        with pytest.raises(ValueError):
            t.evidence(sha256="1" * 64)
        data[section][name] -= 1


def test_group_recovery_uses_panel_opening_drawing_order():
    names = list(t.grid.FIXED)
    records = [
        dict(gear=k, panel=step, **t.reference.flight.key_data(c), result_json="{}")
        for step, j, k in t.grid.motion.cases(names)
        for c in range(8 * j, 8 * j + 8)
    ]
    groups = t.reference.unpack(records, names)
    assert len(groups) == 64 and sum(len(g["records"]) for g in groups) == 512
    assert groups[0]["key"][2] == names[0]
    with pytest.raises(ValueError, match="trailing"):
        t.reference.unpack(records * 2, names)
    with pytest.raises(ValueError, match="order"):
        t.reference.unpack(records[:-1], names)
    records[0], records[1] = records[1], records[0]
    with pytest.raises(ValueError, match="order"):
        t.reference.unpack(records, names)


def test_nominations_distinguish_net_repair_from_gains():
    state = dict(
        parent=dict(successes=5),
        mass_mDa=123,
        methods=dict.fromkeys(
            t.task.METHODS,
            dict(
                id="n",
                move=3,
                successes=6,
                returned=7,
                gained=["04-", "15+"],
                lost=["26-"],
                repaired=False,
                damaged=False,
            ),
        ),
    )
    rows = list(t.decision_rows(dict(drawings=dict.fromkeys(t.task.PARENTS, state))))
    assert len(rows) == 10
    for row in rows:
        assert row["after"] - row["before"] == len(row["gained"]) - len(row["lost"])
        assert not row["repaired"] and not row["damaged"]
