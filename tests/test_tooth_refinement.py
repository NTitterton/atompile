"""Distinguish lag refinement from the effect of a new set of driver angles."""

import gzip
import hashlib
import json
import math

import pytest

from nanollm.workshop import mesh_trials as mesh
from nanollm.workshop import tooth_scan as scan

UNIFORM = "0" * 16
MIXED = "3010100233132320"
PIN = "1d2294cb159239f713c4e0c97d2f15c9711f2a1bed4225428d032bb76ef4b671"


@pytest.fixture(scope="module")
def direct():
    assert scan.p.digest(scan.REPORT) == PIN
    doc = json.loads(scan.REPORT.read_bytes())
    assert scan.p.digest(scan.RAW) == doc["archive"]
    raw = gzip.decompress(scan.RAW.read_bytes())
    assert hashlib.sha256(raw).hexdigest() == doc["reading_sha256"]
    records = json.loads(raw)
    assert len(records) == 21
    assert records.keys() == doc["per_drawing"].keys()
    for key, panels in records.items():
        summary = doc["per_drawing"][key]
        assert summary["differences"] == ([] if key != scan.p.ORIGINAL else None)
        for step, rows in [(16, panels["16"]), (32, panels["64"][::2]), (64, panels["64"])]:
            result = scan.metrics(rows, step)
            assert result == summary["grids"][str(step)]
            assert result["misses"] == 0
    return doc, records


def test_reversal(direct):
    doc, d = direct
    grids = [d[k]["64"] for k in (UNIFORM, MIXED)]

    def rms(entries):
        return math.sqrt(sum(r**2 for r in entries) / len(entries)) / 1000

    def change(phases):
        a, b = [
            rms([v[3] for i, q in enumerate(group) if i % 4 in phases for v in q])
            for group in grids
        ]
        return 100 * (b / a - 1)

    assert [change([i]) for i in range(4)] == pytest.approx(
        [-3.0882, 4.3683, 14.0664, 6.3051], abs=5e-5
    )
    assert change([0, 2]) == pytest.approx(doc["comparison"]["32"]["rms_change_percent"])
    assert change(range(4)) == pytest.approx(doc["comparison"]["64"]["rms_change_percent"])
    assert abs(change([0]) - doc["comparison"]["16"]["rms_change_percent"]) < 0.001
    differences = sorted(
        [
            (v[j][3] ** 2 - u[j][3] ** 2, i, j)
            for i, (u, v) in enumerate(zip(*grids, strict=True))
            for j in (0, 1)
        ],
        reverse=True,
    )
    assert differences[0][1:] == (870, 0)
    assert [group[870][0][3] for group in grids] == [76067, -929510]
    assert all(i % 4 for _, i, _ in differences[:10])
    assert sum(q[0] for q in differences[:10]) / sum(q[0] for q in differences) == pytest.approx(
        0.7803728152
    )


def test_pair_starts(direct):
    doc, d = direct
    plan = json.loads(mesh.PLAN.read_bytes())
    assert (
        scan.p.digest(mesh.PLAN)
        == "f633fd4dd96356fc0609dd6b2db8581751513b544510117294a5a6102369381d"
    )
    assert len(plan["cases"]) == 1024
    seen = set()
    for row in plan["cases"]:
        key = row["drawing"]
        assert key in (UNIFORM, MIXED)
        i, j = row["index"], doc["signs"].index(row["sign"])
        assert row["turn"] == i / 16 and row["rigid"]["reason"] is None
        assert [row["rigid"][k] for k in doc["columns"]] == d[key]["64"][4 * i][j]
        seen.add((key, i, j))
    assert len(seen) == 1024
