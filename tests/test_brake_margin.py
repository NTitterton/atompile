"""The reverse-start probe uses one fixed case and no fitted thresholds."""

import json

import numpy as np
import pytest

from nanollm.workshop import brake_margin as m


def test_panel():
    keys = set(m.schedule())
    assert len(keys) == 69
    assert sum(name != donor for name, donor, _, _ in keys) == 12
    assert all(off == 0 and name == donor for name, donor, off, label in keys if label == "0.625fs")
    assert all(name == donor or off == 0 for name, donor, off, label in keys)
    assert {925 * (1000 + off) / 1000 for _, _, off, _ in keys} == {
        878.75,
        915.75,
        920.375,
        924.075,
        925,
        925.925,
        929.625,
        934.25,
        971.25,
    }


def test_substitution():
    probe = m.Probe("fixture", 16, None, None, "", 43.0)
    assert probe.inertia == 43.0
    assert probe.period == np.pi / 8


def test_matches():
    records = []
    for key in m.schedule():
        _, donor, off, panel = key
        margin = None if off == 1 else 0.1 if donor == "reference" else -0.05
        ok = margin is not None and margin >= 0 and (off != 5 or panel == "5fs")
        records.append(
            dict(
                key=list(key),
                grade=dict(ok=ok),
                margin=margin,
                setting_pN_nm=925 * (1000 + off) / 1000,
            )
        )
    r = m.summary(records)
    assert r["count_by_drawing"] == {"reference": 7, "spring-ring": 0, "spring-varied": 0}
    assert sum(not x["agree"] for x in r["physical"]) == 1
    assert len([x for x in r["physical"] if x["margin_change"] is None]) == 3
    assert all(x["follows_donor"] and x["donor_gap"] == 0 for x in r["substitutions"])
    assert sum(x["different_controls"] for x in r["substitutions"]) == 8
    with pytest.raises(ValueError):
        m.summary(records[:-1])
    with pytest.raises(ValueError):
        m.summary(records + records[:1])


def test_nearest(monkeypatch):
    mesh = m.parts.Mesh(None, None)
    result = dict(
        status="completed", dt_ps=0.005, min_r_over_sigma=0.7, steps=10, sigma_multiplier=1.0
    )
    mount = m.tandem.Mount(81.5, -5.75, 5)
    frame = [0.035] + [0.0] * 7 + [0.7, 1.0]
    record = dict(frame=frame, step=7)
    monkeypatch.setattr(m.parts.Mesh, "place", lambda self, pose: (None, None))
    monkeypatch.setattr(
        m.steady,
        "nearest",
        lambda a, b, c: dict(r_over_sigma=0.7, distance_angstrom=1.855, sigma_angstrom=2.65),
    )
    assert m.inspect(mesh, mount, result, record)["delta_from_floor_A"] == pytest.approx(0.053)
    assert m.inspect(mesh, mount, dict(status="unseated"), None) is None
    for step in [6, 11, True]:
        with pytest.raises(ValueError):
            m.inspect(mesh, mount, result, dict(record, step=step))
    frame[8] = 0.68
    with pytest.raises(ValueError, match="distance"):
        m.inspect(mesh, mount, dict(result, min_r_over_sigma=0.68), record)


def test_published():
    if not m.OUTPUT.exists():
        pytest.skip("Sensitivity panel pending")
    report = json.loads(m.OUTPUT.read_bytes())
    rows = report["records"]
    assert m.summary(rows) == report["summary"]
    assert report["launches"] == len(rows) == 69
    assert report["steps"] == sum(row["result"]["steps"] for row in rows)
    assert report["protocol"] == m.PIN
    for row in rows:
        assert row["physical"] == (row["key"][0] == row["key"][1])
        if row["closest"]:
            assert row["margin"] == pytest.approx(row["closest"]["r_over_sigma"] - 0.68, abs=1e-10)


def test_repeated_substitutions():
    if not m.OUTPUT.exists():
        pytest.skip("Awaiting physical and substituted launches")
    data = json.loads(m.OUTPUT.read_bytes())
    rows = {tuple(row["key"]): row for row in data["records"]}
    counts = data["summary"]["count_by_drawing"]
    assert counts == {"reference": 9, "spring-ring": 7, "spring-varied": 5}
    assert all(row["agree"] for row in data["summary"]["physical"])
    assert sum(row["different_controls"] for row in data["summary"]["substitutions"]) == 8
    for (name, donor, off, panel), row in rows.items():
        closest = row["closest"]
        assert (closest["driver_z"], closest["follower_z"]) == (1, 1)
        assert row["result"]["failed"] == ([] if row["margin"] >= 0 else ["clearance"])
        if name != donor:
            control = rows[donor, donor, off, panel]
            assert row["minimum"] == control["minimum"]
            assert row["grade"] == control["grade"]
            assert row["moment_Da_A2"] == control["moment_Da_A2"]
            assert closest["delta_angstrom"] == control["closest"]["delta_angstrom"]
    for key in counts:
        a, b, c = (rows[key, key, 0, step] for step in ("5fs", "1.25fs", "0.625fs"))
        assert a["grade"]["ok"] == b["grade"]["ok"] == c["grade"]["ok"]
        assert abs(b["margin"] - c["margin"]) < 2e-8
