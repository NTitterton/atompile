"""Recover the lighter wheels and all displayed grades from the public record."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pytest

from atompile.fetch import digest
from scripts.workshop import gallery_second_split as g

s = g.s


def test_reference_trajectory():
    path = Path("reports/split-drive.json")
    proof = json.loads(path.read_bytes())
    raw = s.read(s.drive.RAW, proof["archive"], 12_000_000, True)
    previous = proof["results"][s.START]
    labels = g.parent.timing(previous["motion"])
    body = g.parent.interval_table(s.START, raw[s.START], labels, previous["mass_mDa"])
    assert len(body) == 2 and sum(len(x) for x in body) == 32 and labels["passing"] == 32
    raw[s.START][0]["key"][0] = "another"
    with pytest.raises(ValueError):
        g.parent.interval_table(s.START, raw[s.START], labels, previous["mass_mDa"])


@pytest.fixture(scope="module")
def records():
    if not g.OUTPUT.exists() and not g.REPORT.exists():
        pytest.skip("Awaiting the complete lighter gear gallery")
    note = json.loads(g.REPORT.read_bytes())
    data = g.wheels.c.material(g.OUTPUT, g.PREFIX)
    assert set(data) == {"board", "grades"} and not data["grades"].get("synthetic")
    assert note["program"] == digest(Path(g.__file__)) and note["sha256"] == digest(g.OUTPUT)
    assert note["bytes"] == g.OUTPUT.stat().st_size <= g.LIMIT
    assert note["sources"] == data["board"]["sources"]
    g.wheels.checked(note["sources"])
    g.wheels.checked(data["grades"]["sources"])
    d, h, _ = g.archive.plans()
    return data["board"], data["grades"], d, h, note


def test_no_unreleased_records():
    assert g.REPORT.exists() == g.OUTPUT.exists()


def test_geometry(records):
    b, _, d, _, proof = records
    stats = d["search"]
    old = d["parents"]
    parent = b["parents"][s.START]
    assert parent["absent"] == old["drawings"][s.START]["removed"]
    assert b["shapes"][parent["index"]][0] == old["drawings"][s.START]["carbon_sha256"]
    assert b["formulas"] == [list(s.s.formula(1)), *[list(s.formula(n)) for n in s.LOSSES]]
    count = Counter()
    for group in b["branches"]:
        n = group["loss"]
        removed = [set(parent["absent"])]
        for index, (prev, j, cuts, restore, margin) in enumerate(group["rows"], 1):
            assert 0 <= prev < index
            new = set(removed[prev])
            assert set(restore) <= new
            new.difference_update(restore)
            assert len(cuts) == (2 if prev == 0 else 1)
            for c in cuts:
                assert not new.intersection(c)
                new.update(c)
            removed.append(new)
            carbon, _, drift, _, k, loss, unique = b["shapes"][j]
            assert unique == 1 and loss == n and drift <= 0.05 and len(new) == len(removed[0]) + n
            assert s.e.cut.edge.stamp(sorted(new)) == carbon
            count[carbon] += 1
            ref = dict(
                k_A2=b["shapes"][0][4],
                angles_mdeg=dict(zip(b["tags"], parent["angles"], strict=True)),
            )
            assert s.e.margin(ref, k) == margin
        assert stats["panels"][s.key(s.START, n)]["trials"] == len(group["rows"])
    assert len(count) == sum(count.values()) == proof["visits"] == stats["unique"]


def test_candidates(records):
    b, grades, d, h, proof = records
    vote = d["votes"]
    answer = d["forces"]
    assert grades["search"] == h["search"] and len(grades["cases"]) == vote["cases"]
    calls = 0
    for group in b["branches"]:
        label = s.key(s.START, group["loss"])
        for method, (visit, name) in group["nominations"].items():
            assert name == vote["tickets"][label][method]
            assert (
                b["shapes"][group["rows"][visit - 1][1]][0] == answer["jobs"][name]["carbon_sha256"]
            )
            calls += 1
        for rank, name in enumerate(group["candidates"], 1):
            x = grades["cases"][name]
            assert x["rank"] == rank and x["loss"] == group["loss"]
            for method in g.m.contest.MODELS:
                j = vote["forecasts"]["names"].index(name)
                assert x["probabilities"][method] == vote["forecasts"]["probabilities"][method][j]
                assert x["orders"][method] == 1 + vote["orders"][label][method].index(name)
    assert proof["tickets"] == calls == 18
    assert grades["selected"] == answer["decision"]["selected"] == proof["selected"]


def test_measurements(records):
    b, grades, d, _, proof = records
    selected = grades["selected"]
    assert set(grades["wheels"]) == {s.START, *d["forces"]["jobs"]}
    n = 0
    for name, row in grades["wheels"].items():
        result = d["parents" if name == s.START else "forces"]["results"][name]
        for key, test in zip(b["tags"], row["levels"]["middle"], strict=True):
            assert all(result["directions"][key][k] == v for k, v in test.items())
        if name not in (s.START, selected):
            assert row["motion"] is None
            continue
        run = row["motion"]
        credits = []
        for sign, data in enumerate(run["intervals"]):
            for j, pair in enumerate(data):
                assert len(pair) == 2 and all(len(x) == 3 for x in pair)
                passed = run["grades"][sign][j]
                assert passed == all(0.9 <= r[0] <= 1.1 for step in pair for r in step)
                credits.append(min(math.fsum(q[1] for q in x) / 3 for x in pair) if passed else 0.0)
        assert math.fsum(credits) / 32 == run["mean_eV"]
        assert len(credits) == 32
        n += 32
    assert n == proof["starts"] == 64 and proof["signed"] == 8 * len(grades["wheels"])
