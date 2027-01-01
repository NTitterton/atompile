"""Verify the occurrence graph and physical meaning of every displayed point."""

import json
from pathlib import Path

import pytest

from atompile.fetch import digest
from scripts.workshop import gallery_lineages as g

e = g.e


def test_geometry_rejections():
    data, stock = g.parent()
    book = e.registered(g.PINS[str(e.ROOTS)])
    history = {
        k: {
            a: [
                dict(
                    round=1,
                    children=[
                        dict(book["roots"][k]["arms"][a]["proposals"][0], k_A2=None, margin=None)
                    ],
                )
            ]
            for a in e.ARMS
        }
        for k in e.STARTS
    }
    branches, stored, _ = g.structures(data, stock, history)
    assert set(branches) == set(e.STARTS) and len(stored) >= 8
    bad = history[e.STARTS[0]]["field"][0]["children"][0]
    for k, v in (
        ("parent", "a" * 64),
        ("novel", []),
        ("caps", 1),
        ("carbon_sha256", "0" * 64),
        ("center_change_A", 0.123),
        ("estimate", None),
    ):
        old = bad[k]
        bad[k] = v
        with pytest.raises(ValueError):
            g.structures(data, stock, history)
        bad[k] = old


def assets():
    d = g.wheels.c.material(g.OUTPUT, g.PREFIX)
    source = g.wheels.c.material(g.wheels.OUTPUT, g.wheels.PREFIX)
    return d, source


def test_sources():
    receipt = json.loads(g.REPORT.read_bytes())
    d, source = assets()
    assert not d["sources"].get("synthetic")
    assert receipt["program"] == digest(Path(g.__file__))
    assert receipt["bytes"] == g.OUTPUT.stat().st_size <= g.LIMIT
    assert receipt["sha256"] == digest(g.OUTPUT)
    assert receipt["sources"] == d["sources"]
    g.wheels.checked(receipt["sources"])
    assert receipt["driver"] == source["driver_sha256"] == d["driver"]
    assert receipt["visits"] == d["visits"] and receipt["distinct"] + 4 == len(d["shapes"])
    assert len(d["extra"]) == receipt["extra_caps"] and receipt["tickets"] == 28
    assert receipt["tested"] + 4 == len(d["measured"]) and receipt["tests"] == receipt["tested"] * 8
    assert list(e.TAGS) == d["signs"] and d["mass_mDa"] == e.MASS and d["torque"] == e.cut.TORQUE
    result = json.loads(e.RESULT.read_bytes())
    assert receipt["passed"] == result["decision"]["all_eight"]
    raw = e.read(e.RAW, d["sources"][str(e.RAW)], e.LIMIT, True)
    votes = json.loads(e.CHOICES.read_bytes())
    for root, entry in d["roots"].items():
        for arm, rows in entry["arms"].items():
            it = iter(rows)
            for generation in raw[root][arm]:
                for j, child in enumerate(generation["children"]):
                    row = next(it)
                    assert (row["depth"], row["turn"], row["rank"]) == (
                        generation["round"],
                        j,
                        child["rank"],
                    )
                    assert row["cut"] == child["remove"] and row["fill"] == child["fill"]
                    assert row["id"] == child["carbon_sha256"]
                    assert row["expected"] == (
                        child["estimate"]["margin"] if arm == "field" else None
                    )
                    record = d["shapes"][row["id"]]
                    assert record["margin"] == child["margin"] and record["k_A2"] == child["k_A2"]
            assert next(it, None) is None
        for player, ends in entry["tickets"].items():
            assert 1 <= len(ends) <= 2
            name = votes["tickets"][root][player]
            job = votes["jobs"][name]
            seen = d["measured"][job["carbon_sha256"]]
            assert seen["name"] == name
            assert seen["tests"] == g.previous.cases(job, result["results"][name])
            for arm, slot in ends:
                assert entry["arms"][arm][slot - 1]["id"] == job["carbon_sha256"]


def test_links():
    d, source = assets()
    assert len(d["roots"]) == 4
    known = set()
    n = 0
    original = set(source["old"])
    covered = {k for path in source["cut"] + source["fill"] for k in path}
    assert len(covered) == 525
    arrays = g.wheels.unpack(source["stock"])
    bank = {(a, b): pos for a, b, pos in source["caps"] + d["extra"]}
    assert len(bank) == len(source["caps"]) + len(d["extra"])
    for root, entry in d["roots"].items():
        assert root in e.STARTS and set(entry["tickets"]) == set(e.METHODS)
        base = original.union(*[source["cut"][v] for v in entry["paths"]])
        assert e.cut.edge.stamp(sorted(base)) == entry["id"]
        known.add(entry["id"])
        for arm, visits in entry["arms"].items():
            sites = [base]
            seen = set()
            ends = {i for group in entry["tickets"].values() for a, i in group if a == arm}
            for i, row in enumerate(visits, 1):
                n += 1
                key = row["id"]
                assert key not in seen
                known.add(key)
                seen.add(key)
                j = row["parent"]
                assert 0 <= j < i
                assert row["depth"] == (visits[j - 1]["depth"] + 1 if j else 1)
                assert (row["expected"] is not None) == (arm == "field")
                previous = sites[j]
                assert set(row["fill"]) <= previous and previous.isdisjoint(row["cut"])
                assert 2 <= len(row["cut"]) == len(row["fill"]) <= 10
                after = previous.difference(row["fill"]).union(row["cut"])
                sites.append(after)
                assert e.cut.edge.stamp(sorted(after)) == key
                shape = d["shapes"][key]
                assert shape["novel"] == len((original ^ after) - covered) > 0
                assert 0 <= shape["drift"] <= 0.05 and len(after) == len(original) + 24
                if i in ends or i in (1, len(visits)):
                    z, _, bonds = g.wheels.reconstruct(arrays, bank, after, shape["sha"])
                    assert len(z) == source["atoms"] and len(bonds) == shape["bonds"]
            assert ends and all(0 < i <= len(visits) for i in ends)
    assert n == d["visits"]
    assert known == set(d["shapes"])
    assert len({v["sha"] for v in d["shapes"].values()}) == len(known)
    assert set(d["measured"]) <= known
