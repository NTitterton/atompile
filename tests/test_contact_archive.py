"""Recreate the reference slice and, when released, every original launch."""

from __future__ import annotations

import json
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import contact_archive as a

m = a.m


@pytest.fixture(scope="module")
def reference():
    docs, pins, _ = a.old.plans()
    fixed = m.bt.require(docs, pins)
    prior = a.old.groups(docs)
    flags = list(m.bt.coverage(m.bt.streams(prior, docs, fixed)))
    docs.update(
        move_plan=json.loads(m.teeth.PLAN.read_bytes()),
        gain_plan=json.loads(m.gains.PLAN.read_bytes()),
        steps={"coverage": m.d.stamp(flags)},
    )
    return docs, fixed


def test_retain_exactly_the_selected_references(reference):
    docs, fixed = reference
    coverage, selected = a.references(docs, fixed)
    order = m.schedule(docs, coverage)
    assert set(order["reference"]) == set(selected)
    assert len(set.union(*(set(keys) for keys in order.values()))) == 11181
    table = a.tables.bounded(selected.values(), a.LAUNCH)
    assert len(table) == 1980
    m.expect(table.to_pylist(), list(selected.values()))
    for key, r in selected.items():
        w, i, b, t = key
        check = m.variant(
            w,
            r["role"],
            i,
            b,
            t,
            json.loads(r["record"]),
            fixed[w]["moment_Da_A2"],
            docs["service"],
        )
        m.expect(r, check)
    disputed, passed = m.candidates(coverage)
    assert len(disputed) == 195 and len(passed) == 795
    assert not set(disputed) & set(passed)
    with pytest.raises(ValueError):
        m.schedule(docs, coverage[:-1])


def test_ordering_checks_every_setting(reference):
    docs, fixed = reference
    raw = a.old.groups(docs)
    sample = next(m.bt.labels(raw[0], fixed, docs["service"]))
    w = sample["drawing"]
    spec = docs["service"]
    i = sample["start"]
    b = sample["brake_pN_nm"]
    step = raw[0]["key"][0]
    key = w, i, b, step
    order = {k: [] for k in m.PARTS}
    order["reference"].append(key)
    data = {k: [] for k in m.PARTS}
    groups = m.families(docs["move_plan"], docs["gain_plan"])
    moments = {w: fixed[w]["moment_Da_A2"]}
    correct = dict(sample, closest_record=None, closest_tooth=None)
    data["reference"] = [correct]
    assert m.validate(order, groups, data, moments, spec) == {key: correct}
    for row in (
        dict(correct, passed=not correct["passed"]),
        dict(correct, role="shared"),
        dict(correct, steps=True),
        dict(correct, closest_record="{}"),
        dict(correct, brake_pN_nm=b + 1.0),
    ):
        with pytest.raises(ValueError):
            m.validate(order, groups, dict(data, reference=[row]), moments, spec)


@pytest.fixture(scope="module")
def recovered():
    if not all(q.OUT.is_file() for q in (m.teeth, m.gains, m.steps)):
        pytest.skip("Contact studies in progress")
    docs, items = a.make()

    class Output(dict):
        def batches(self, kind, split):
            yield from self[kind, split].to_batches(max_chunksize=221)

    db = Output()
    for name, split, table in items:
        buffer = pa.BufferOutputStream()
        pq.write_table(table, buffer, compression="zstd", row_group_size=211)
        db[name, split] = pq.read_table(buffer.getvalue(), use_threads=False)
        assert db[name, split].equals(table)
    return docs, db


def test_complete(recovered):
    docs, db = recovered
    outcome = m.replay(db)
    assert (outcome["launches"], outcome["wheels"], outcome["new"]) == (11181, 279, 9201)
    assert sum(outcome["nearest_by_tooth"].values()) == 5200
    assert outcome["results"] == m.overview(docs)
    assert {k: sum(v.values()) for k, v in outcome["patterns_by_group"].items()} == m.COUNT[
        "matched"
    ]
    assert outcome["patterns_by_group"]["disputed"] == docs["steps"]["patterns"]


def test_every_launch_has_one_series(recovered):
    _, db = recovered
    points = {}
    for part in m.PARTS:
        for row in m.flights(db, part):
            stamp = (row["drawing"], row["start"], row["brake_pN_nm"], row["step_fs"])
            assert stamp not in points
            raw = json.loads(row["record"])
            assert row["passed"] is (
                raw["status"] == "completed" and not (row["failures"] or row["over_budget"])
            )
            points[stamp] = row["passed"]
    counts = Counter()
    for name in m.NAMES:
        for row in m.matches(db, name):
            k = row["drawing"], row["start"], row["brake_pN_nm"]
            flags = [points.pop((*k, value)) for value in row["steps_fs"]]
            assert flags == row["passes"]
            assert row["pattern"] == "".join("1" if yes else "0" for yes in flags)
            counts[name] += 1
    assert counts == m.COUNT["matched"] and not points


def test_all_pins(recovered):
    docs, _ = recovered
    base, pins, _ = a.plans()
    assert base == docs and len(m.require(docs, pins)) == 8
    with pytest.raises(ValueError):
        m.require(docs, pins | {"gain_plan": "0" * 64})
    with pytest.raises(ValueError):
        m.require(docs | {"shared": docs["shared"] | {"recorded": 0}}, pins)
    if a.RECEIPT.exists():
        receipt = json.loads(a.RECEIPT.read_bytes())
        assert all(receipt[k] == v for k, v in a.details().items())
