"""Trace both recorded slopes back to the five signed loads on each drawing."""

import json
import math
from pathlib import Path

import pytest


def test_twist_report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import swap_twist as w

    report = json.loads(Path("reports/swap-twist.json").read_bytes())
    assert w.run(None, report) == report


def test_pair_slopes():
    report = json.loads(Path("reports/swap-twist.json").read_bytes())
    selection = json.loads(Path("reports/swap-choices.json").read_bytes())
    q = report["measurements"]
    assert len(q) == 6
    reference = {}
    for seed, pair in report["paired"].items():
        for method, r in pair["results"].items():
            item = q[selection["selection"][seed][method]["carbon_sha256"]]
            rows = {t["angle_deg"]: t["refined"] for t in item["trials"]}
            assert set(rows) == {0, 0.1, -0.1, 0.2, -0.2}
            assert all(t["valid"] and t["final_contacts"]["lost_bonds"] == 0 for t in rows.values())
            assert r["mass"] == pair["initial"]["mass"] <= 0.9
            for i, theta in enumerate((0.1, 0.2)):
                plus, minus = rows[theta], rows[-theta]
                slope = (plus["holding_eV_per_rad"] - minus["holding_eV_per_rad"]) / (
                    2 * math.radians(theta)
                )
                curvature = (
                    (plus["energy_eV"] - rows[0]["energy_eV"])
                    + (minus["energy_eV"] - rows[0]["energy_eV"])
                ) / math.radians(theta) ** 2
                stored = item["stiffness"]["final"][i]
                assert stored["torque_eV_per_rad2"] == pytest.approx(slope, rel=1e-11)
                assert stored["energy_eV_per_rad2"] == pytest.approx(curvature, rel=1e-8)
                inferred = slope / r["measured"][i]
                assert reference.setdefault(theta, inferred) == pytest.approx(inferred, rel=1e-12)
                assert pair["changes"][method]["measured"][i] == pytest.approx(
                    r["measured"][i] - pair["initial"]["measured"][i]
                )
                assert pair["local_minus_random"]["measured"][i] == pytest.approx(
                    pair["results"]["local"]["measured"][i]
                    - pair["results"]["random"]["measured"][i]
                )
            assert (r["status"] == "below") == (r["measured"][0] < report["criteria"])
