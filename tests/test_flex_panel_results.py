"""Recompute the matches from public per-arm results and verify both relaxation paths."""

import json
from itertools import chain
from pathlib import Path

from atompile import sector_flex as s
from atompile import sector_restarts as h
from atompile.fetch import digest


def load(name):
    return json.loads(Path("reports", name + ".json").read_bytes())


def test_same_shapes_and_two_completed_runs():
    direct = load("sector-flex")
    repeat = load("sector-flex-repeat")
    assert repeat["inputs"] == direct["inputs"]
    assert repeat["states"] == 365
    assert sorted(v["partial"] for v in repeat["partial"].values()) == [0, 5]
    assert direct["audit"] == digest(Path("reports/sector-flex-audit.json"))
    count = 0
    both = 0
    common = 0
    records = []
    for key, edits in direct["comparisons"].items():
        assert set(edits) == set("ABCDEF")
        for letter, arcs in edits.items():
            assert len(arcs) == 2
            for j, record in arcs.items():
                a, b = (direct["responses"][key + "." + role][j] for role in ("parent", letter))
                assert record == s.compare(a, b, record["spring_ppm"])
                records.append(record)
            predicted = all(q["spring_pass"] for q in arcs.values())
            passed = all(q["grade"] == "passed" for q in arcs.values())
            count += predicted
            both += passed
            common += passed and predicted
    assert (count, both, common) == (15, 7, 3)
    assert s.summary(records) == direct["summary"]
    assert direct["summary"]["resolved"] == 68
    assert direct["summary"]["grades"]["pass.unavailable"] == 4
    assert direct["players"]["ordered"]["league"]["passed_both"] == 3
    assert direct["players"]["ordered"]["supervised"]["passed_both"] == 4


def test_energy_comparison():
    q = load("sector-flex")
    arcs = [r for obj in q["responses"].values() for r in obj.values() if r["status"] == "resolved"]
    records = list(chain.from_iterable(v["pairs"].values() for v in arcs))
    assert len(arcs) == 80 and len(records) == 160
    assert sum(r["energy_eV"] < 0 for r in records) == 8
    assert sum(abs(r["energy_error"]) > 0.1 for r in records) == 12
    assert sum(abs(a["amplitude_shift"]) > 0.02 for a in arcs) == 13


def test_recovery_pairing():
    first = load("sector-flex")
    alternate = load("sector-restarts")
    assert alternate["direct"] == digest(Path("reports/sector-flex.json"))
    assert alternate["first"] == first["audit"]
    assert alternate["restarted"] == digest(Path("reports/sector-restarts-audit.json"))
    entries = alternate["comparisons"]
    for label, row in entries.items():
        key, j = label.rsplit(".", 1)
        assert row["direct"] == first["comparisons"][key]["A"][j]
        a, b = [
            [q["responses"][key + "." + name][j] for name in ("parent", "A")]
            for q in (first, alternate)
        ]
        assert row == h.pair(a, b, row["direct"]["spring_ppm"])
    summary = h.summarize(list(entries.values()))
    assert summary == alternate["summary"]
    assert summary["same_grade"] == 10
    assert summary["pass_both"] == 4
    assert summary["unavailable"] == 2
    values = [
        entries["updated.240317.0412." + j][k]["ppm"][str(t)]
        for j in ("3", "7")
        for k in ("direct", "restarted")
        for t in (500, 1000)
    ]
    assert 5834 < min(values) < 5835
