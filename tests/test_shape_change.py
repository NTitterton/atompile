"""Compare sampled paths and check signs of external work using known forces."""

import gzip
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atompile import shape_change as s
from atompile.fetch import digest


def system():
    z = np.array([6, 6, 6, 1])
    x = np.array([[0.0, 0, 0], [45, 1, 0], [-45, -1, 0], [20, 1, 0]])
    a = x.copy()
    b = x.copy()
    b[1, 1] += 1
    b[2, 1] -= 1
    return s.Line(z, x, a, b, 0)


def histories():
    line = system()
    points = []
    for i in range(65):
        y = s.position(line.a, line.b, None, i)
        row = line.measure(i, y, np.zeros_like(y))
        points.append(
            dict(
                **row, contacts=dict(lost_bonds=0, inner=0), index=i, energy_eV=i * (64 - i) / 1024
            )
        )
    bent = deepcopy(points)
    for p in bent:
        p["energy_eV"] *= 0.6
    return dict(straight=points, bent=bent)


def test_coordinates():
    line = system()
    knots = [s.blend(line.a, line.b, j / 8) for j in range(1, 8)]
    knots[3][3, 1] += 0.5
    for i in range(65):
        y = s.position(line.a, line.b, knots, i)
        row = line.measure(i, y, 3 * line.unit)
        assert row["tangential_eV_A"] < 1e-12
        assert row["constraint_eV_A"] == pytest.approx(-3)
        assert row["maximum_A"] == pytest.approx(max(0, 1 - abs(i - 32) / 8) / 2)
    with pytest.raises(ValueError):
        line.measure(0, y, 3 * line.d)
    y[0, 1] += 0.02
    with pytest.raises(ValueError):
        line.measure(64, y, 3 * line.d)
    with pytest.raises(ValueError):
        s.position(line.a, line.b, knots, 65)


def test_work():
    panel = histories()
    columns = s.work(panel["straight"], 1000)
    assert columns["forward"][0] == columns["reverse"][-1] == 0
    assert columns["forward"][-1] == pytest.approx(-45 / 2026 * 1000 / s.EV_TO_PN_NM)
    assert columns["reverse"][0] == pytest.approx(columns["forward"][-1])
    assert columns["reverse"] == pytest.approx(columns["opposite"])
    record = s.compare(panel, 500)
    assert record["changes_eV"]["internal"] == pytest.approx(0.4)
    assert record["paths"]["straight"]["at"]["internal"] == 32
    panel["bent"][8]["tangential_eV_A"] = 2e-6
    bad = s.compare(panel, 500)
    assert not bad["resolved"] and bad["changes_eV"] is None
    report = s.totals(dict(first=record, second=bad))
    assert report["unresolved"] == 1 and report["resolved"] == 1
    assert report["comparisons"]["internal"]["lower"] == 1
    panel["straight"][5]["contacts"]["inner"] = 1
    assert s.compare(panel, 500)["paths"]["straight"]["damaged"] == [5]
    panel["straight"][0]["energy_eV"] += 0.001
    with pytest.raises(ValueError):
        s.compare(panel, 1000)


def test_endpoints():
    plan = json.loads(Path("reports/shape-change-plan.json").read_bytes())
    assert plan["study"] == digest(Path("configs/shape-change.json"))
    assert plan["runner"] == digest(Path("scripts/workshop/shape_change.py"))
    assert plan["sources"][s.__name__] == digest(Path(s.__file__))
    trials = plan["trials"]
    assert len(trials) == 17 and len(set(t["initial"] for t in trials.values())) == 8
    assert all(t["energy_A_eV"] > t["energy_B_eV"] + s.TOLERANCE for t in trials.values())
    assert len({t["changed"] for t in trials.values()}) == 17


def test_recorded_paths():
    output = Path("reports/shape-change.json")
    if not output.exists():
        pytest.skip("Waiting for the two independent path calculations")
    plan = Path("reports/shape-change-plan.json")
    headers = json.loads(plan.read_bytes())["trials"]
    raw = output.with_suffix(".json.gz")
    summary = json.loads(output.read_bytes())
    assert summary["plan"] == digest(plan)
    assert summary["samples"] == digest(raw)
    with gzip.open(raw) as f:
        items = json.load(f)
    assert set(items) == set(headers) == set(summary["histories"])
    for k, t in items.items():
        result = summary["histories"][k]
        if t.get("failure"):
            assert result["stop"] == t["failure"] and not result["resolved"]
            continue
        assert result == dict(**s.compare(t["curves"], headers[k]["torque"]), stop=None)
        for v in t["curves"].values():
            assert len(v) == 65
            assert v[0]["energy_eV"] == pytest.approx(headers[k]["energy_A_eV"], abs=2e-6)
            assert v[-1]["energy_eV"] == pytest.approx(headers[k]["energy_B_eV"], abs=2e-6)
            assert max(abs(q["progress"] - i / 64) for i, q in enumerate(v)) <= s.AXIS
    assert s.totals(summary["histories"]) == summary["counts"]
