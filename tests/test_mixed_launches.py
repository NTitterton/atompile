"""Reconstruct each changed launch and the second-half speed diagnosis."""

import gzip
import json
from collections import Counter
from pathlib import Path

import pytest

from atompile.fetch import digest


def test_lost_starts():
    folder = Path("reports")
    file = folder / "mixed-results.json"
    if not file.exists():
        pytest.skip("Requires the two released launch passes")
    result = json.loads(file.read_bytes())
    header = folder / "tooth-motion.json"
    log = folder / "tooth-motion.json.gz"
    assert result["motion_report"] == digest(header)
    doc = json.loads(header.read_bytes())
    assert digest(log) == doc["archive"]
    assert doc["recorded"] == doc["repeated"] == 2560 and doc["steps"] == 866880000
    with gzip.open(log, "rb") as f:
        records = json.load(f)
    rows = {}
    for group in records:
        panel, start, key = group["key"]
        for step in group["records"]:
            slot = (panel, start, step["drive"], step["start"], key)
            assert slot not in rows
            rows[slot] = step["result"]
    assert len(rows) == 2560 and all(v["status"] == "completed" for v in rows.values())
    ref = result["motion"]["period-1"]
    trial = result["motion"]["period-16"]
    primary = result["primary"]["both"]
    a = set(map(tuple, result["results"][ref]["both"]["both_steps"]))
    b = set(map(tuple, result["results"][trial]["both"]["both_steps"]))
    assert sorted(a - b) == list(map(tuple, primary["lost"]))
    assert sorted(b - a) == list(map(tuple, primary["gained"]))
    assert (len(a), len(b), len(a & b)) == (111, 103, 101)
    stop = Counter()
    speeds = []
    for j, motor, start in a - b:
        assert motor == "torque"
        low, high = (rows[t, j, motor, start, trial] for t in ("5fs", "1.25fs"))
        stop[tuple(sorted(high["failures"]))] += 1
        speeds.append(high["late_throughput"])
        if "settled" in low["failures"]:
            assert low["late_throughput"] < 0.9
    assert stop == {
        ("settled",): 8,
        ("clearance", "settled"): 1,
        ("clearance", "settled", "support"): 1,
    }
    assert min(speeds) == pytest.approx(0.81521, abs=0.000005)
    assert max(speeds) == pytest.approx(0.89981, abs=0.000005)
    assert all(v["both"]["guaranteed_pN_nm"] is None for v in result["results"].values())
