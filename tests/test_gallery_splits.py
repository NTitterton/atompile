"""Reconstruct every route, force label and position of a displayed Split Paths wheel."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from atompile.fetch import digest
from scripts.workshop import gallery_split_results as r
from scripts.workshop import gallery_splits as g

m, e, s = g.m, g.e, g.s


def checked(lib):
    proof = json.loads(lib.REPORT.read_bytes())
    data = g.wheels.c.material(lib.OUTPUT, lib.PREFIX)
    assert not data.get("synthetic")
    assert proof["program"] == digest(Path(lib.__file__))
    assert proof["bytes"] == lib.OUTPUT.stat().st_size <= lib.LIMIT
    assert proof["sha256"] == digest(lib.OUTPUT)
    assert proof["sources"] == data["sources"]
    g.wheels.checked(data["sources"])
    return data, proof


def test_search_table():
    d, receipt = checked(g)
    stock = g.wheels.c.material(g.wheels.OUTPUT, g.wheels.PREFIX)
    assert d["version"] == "gallery-splits-1"
    assert receipt["driver"] == d["driver"] == stock["driver_sha256"]
    assert d["tags"] == list(e.TAGS) and d["scale"] == e.cut.SCALE
    assert d["torque_pN_nm"] == 1070
    assert len(d["branches"]) == receipt["branches"] == 12
    assert receipt["visits"] == d["visits"] == 4760
    assert receipt["distinct"] == d["distinct"] == 3864
    assert len(d["shapes"]) == 3868 and receipt["roots"] == 4
    assert len({x[0] for x in d["shapes"]}) == len({x[1] for x in d["shapes"]}) == 3868
    assert receipt["tickets"] == 36 and receipt["nominees"] == 17
    assert len(d["extra"]) == receipt["extra_caps"]
    assert d["formulas"] == [
        [6589, 3506, 11425, 121998151],
        *[list(s.formula(i)) for i in s.OFFSETS],
    ]
    assert digest(g.OUTPUT) == r.DIAGRAMS and digest(g.REPORT) == r.PROOF
    plan = s.read(s.SEARCH, g.SEARCH, s.SIZE)
    history = s.read(s.RAW, plan["archive"], s.LIMIT, True)
    old = s.read(e.RESULT, g.PREVIOUS, s.SIZE)
    _, base = g.earlier.parent()
    visits = Counter()
    for name, parent in d["parents"].items():
        idx = parent["index"]
        visits[idx] += 1
        assert parent["absent"] == old["drawings"][name]["removed"]
        assert d["shapes"][idx][0] == e.cut.edge.stamp(parent["absent"])
        assert d["shapes"][idx][5] == -1
        assert d["shapes"][idx][4] == old["jobs"][name]["k_A2"]
        assert parent["angles"] == [
            old["results"][name]["directions"][k]["along_mdeg"] for k in d["tags"]
        ]
    for b, key in zip(d["branches"], m.BRANCHES, strict=True):
        assert key == (b["root"], b["loss"])
        group = s.key(*key)
        ancestor = d["parents"][b["root"]]
        ids = [d["shapes"][ancestor["index"]][0]]
        order = 0
        calibration = s.calibration(old, base, b["root"])
        assert d["reference"]["angles"] == [
            calibration["reference"]["angles_mdeg"][t] for t in e.TAGS
        ]
        assert d["reference"]["k"] == calibration["reference"]["k_A2"]
        for j, stage in enumerate(history[group]):
            assert b["starts"][j] == order + 1
            for item in stage["rows"]:
                prev, idx, cut, fill, a, z = b["rows"][order]
                visits[idx] += 1
                assert ids[prev] == item["parent"] and 0 <= prev < b["starts"][j]
                shape = d["shapes"][idx]
                assert shape[0] == item["carbon_sha256"]
                assert shape[2:6] == [
                    item["center_change_A"],
                    item["caps"],
                    item["k_A2"],
                    b["loss"],
                ]
                assert cut == item["remove"] and fill == item["fill"]
                assert (
                    item["margin"]
                    == dict(parent=a, reference=z)
                    == s.margins(calibration, shape[4])
                )
                ids.append(shape[0])
                order += 1
        assert order == len(b["rows"]) and len(set(ids)) == len(ids)
        assert set(b["nominations"]) == set(s.NOMINEES)
        for method, (place, name) in b["nominations"].items():
            assert name == plan["tickets"][group][method]
            assert ids[place] == plan["jobs"][name]["carbon_sha256"]
    assert {i: v[6] for i, v in enumerate(d["shapes"])} == dict(visits)


def test_rebuild():
    d, _ = checked(g)
    source = g.wheels.c.material(g.wheels.OUTPUT, g.wheels.PREFIX)
    original = set(source["old"])
    covered = {k for path in source["cut"] + source["fill"] for k in path}
    arrays = g.wheels.unpack(source["stock"])
    caps = {(a, b): p for a, b, p in source["caps"] + d["extra"]}
    assert len(caps) == len(source["caps"]) + len(d["extra"])
    checked_caps = set()
    for b in d["branches"]:
        gone = [set(d["parents"][b["root"]]["absent"])]
        ends = {k for k, _ in b["nominations"].values()}
        for i, (prev, idx, chains, fill, *_) in enumerate(b["rows"], 1):
            assert len(chains) == (2 if prev == 0 else 1)
            cuts = {k for chain in chains for k in chain}
            assert all(2 <= len(p) <= 10 for p in [*chains, fill])
            assert len(cuts) - len(fill) == (0 if prev else b["loss"])
            assert set(fill) <= gone[prev] and gone[prev].isdisjoint(cuts)
            child = gone[prev].union(cuts).difference(fill)
            key, sha, drift, _, _, loss, _ = d["shapes"][idx]
            assert len(child) == len(original) + 24 + loss and (child ^ original) - covered
            assert e.cut.edge.stamp(sorted(child)) == key and 0 <= drift <= 0.05
            gone.append(child)
            if i in ends or i in (1, len(b["rows"])):
                z, _, bonds = g.wheels.reconstruct(arrays, caps, child, sha)
                c, h, cc, _ = s.formula(loss)
                assert len(z) == c + h and len(bonds) == cc + h
                if i in ends:
                    checked_caps.add(key)
    assert len(checked_caps) == 17


def test_missed_signs_are_literal():
    old = json.loads(Path("reports/light-drive-evolved.json").read_bytes())
    row = old["result"]["motion"]
    data = r.timing(row)
    assert data["passing"] == 31 and not data["grades"][0][1] and all(data["grades"][1])
    with pytest.raises(ValueError):
        r.timing(dict(row, passing=32))
    with pytest.raises(ValueError):
        r.timing(dict(row, misses=[[1, "bad"]]))
    before = s.read(e.RESULT, g.PREVIOUS, s.SIZE)["results"]["grown-032"]
    assert sum(v["passed"] for v in r.directions(before, 1070, e.MASS)) == 6
    before["directions"]["26+"]["passed"] = True
    with pytest.raises(ValueError):
        r.directions(before, 1070, e.MASS)


def test_measurements():
    if not r.REPORT.exists():
        assert not r.OUTPUT.exists() and not r.OUTPUT.is_symlink()
        pytest.skip("The measured gallery has not been assembled")
    d, proof = checked(r)
    graph, _ = checked(g)
    assert d["version"] == "gallery-split-results-1" and d["search"] == g.SEARCH
    assert proof["signed"] == 232 and proof["wheels"] == 21
    docs, pins, _ = g.archive.plans()
    assert d["selected"] == proof["selected"] == docs["forces"]["decision"]["selected"]
    assert proof["starts"] == 32 * (len(docs["drive"]["results"]) + 1)
    assert d == dict(r.scores(graph, docs, pins), sources=d["sources"])
    for name, wheel in d["wheels"].items():
        center = docs["parents" if name in s.STARTS else "forces"]["results"][name]
        for k, readings in wheel["levels"].items():
            truth = center if k == "middle" else docs["window"]["results"][k][name]
            assert len(readings) == 8
            for tag, item in zip(e.TAGS, readings, strict=True):
                row = truth["directions"][tag]
                assert item == {key: row[key] for key in item}
                assert item["passed"] == (
                    item["valid"] and item["returns"] and 20 <= item["along_mdeg"] <= 40
                )


def test_grid_recovery():
    if not r.REPORT.exists():
        pytest.skip("Await archived launch records")
    doc, _ = checked(r)
    original = doc["wheels"]["grown-032"]["motion"]
    repaired = doc["wheels"][doc["selected"]]["motion"]
    assert original["grades"][0][1] is False and repaired["grades"][0][1] is True
    for row in [original, repaired]:
        values = row["intervals"]
        assert [len(side) for side in values] == [16, 16]
        assert all(
            len(grids) == 2 and all(len(x) == 3 for x in grids) for side in values for grids in side
        )
        for side in range(2):
            for j in range(16):
                ok = all(0.9 <= r[0] <= 1.1 for band in values[side][j] for r in band)
                assert ok == row["grades"][side][j]
    for step in range(2):
        assert 0.8991 < original["intervals"][0][1][step][2][0] < 0.8992
        assert 0.9261 < repaired["intervals"][0][1][step][2][0] < 0.9262
