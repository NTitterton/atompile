"""Keep the exact source identity, sparse launch records and 64-bit energy sums."""

from __future__ import annotations

import copy
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import tooth_subset_archive as b

m, d = b.m, b.d


def source():
    docs, pins = {}, {}
    for key, name in m.PLANS.items():
        if key == "result":
            docs[key] = dict(
                protocol=m.s.PIN,
                plan=m.FIXED["plan"],
                version=m.s.VERSION,
                payload="0" * 64,
                archive="1" * 64,
            )
            pins[key] = "2" * 64
            continue
        path = b.sources()[name + ".json"]
        docs[key] = json.loads(path.read_bytes())
        pins[key] = b.digest(path)
    return docs, pins


def test_pins_and_nominees():
    docs, pins = source()
    assert len(m.require(docs, pins)["words"]) == 69
    assert len(b.sources()) == len(m.PLANS) + 3
    assert set(b.RAW) == {"restore-symmetry"}
    assert tuple(b.TYPES) == m.FIELDS
    for name in m.PLANS:
        if name == "result":
            continue
        with pytest.raises(ValueError):
            m.require(docs, {**pins, name: "7" * 64})
    bad = copy.deepcopy(docs)
    bad["plan"]["groups"]["league"]["wheels"].reverse()
    with pytest.raises(ValueError):
        m.require(bad, pins)
    docs["nominations"]["roles"]["local"] = "0" * 16
    with pytest.raises(ValueError):
        m.require(docs, pins)


def again(table):
    out = pa.BufferOutputStream()
    pq.write_table(table, out, compression="zstd", row_group_size=51)
    return pq.read_table(out.getvalue(), use_threads=False).to_pylist()


def test_nested_data_types():
    assert (
        b.TYPES["drawings"].field("short").type.field("sums_micro_eV").type.value_type.value_type
        == pa.int64()
    )
    assert b.TYPES["edges"].field("credit").type == pa.int64()
    assert b.TYPES["members"].field("delta_credit").type == pa.int64()
    plan = source()[0]["plan"]
    ref = m.s.REF
    result = dict(
        scores={w: dict(robust=0, credit=0, mask="0" * 32, score=0.0) for w in plan["words"]}
    )
    result["scores"][ref].update(
        dict(robust=1, mask="0" * 31 + "1", credit=1_000_000, score=1 / 256)
    )
    result["groups"] = {k: m.s.explain(g, result["scores"]) for k, g in plan["groups"].items()}
    for name, fn in zip(m.FIELDS[1:], (m.member_rows, m.edge_rows, m.order_rows), strict=True):
        table = b.original.bounded(fn(plan, result), b.TYPES[name])
        m._equal(again(table), fn(plan, result))
        assert len(table) == m.sizes()[name]["recorded"]
    assert all(
        p["first_count_or_score"] == 1 and p["first_loss_or_score"] == 1 for p in again(table)
    )


def test_verification_when_published():
    if not b.RECEIPT.exists() or not b.PROOF.exists():
        pytest.skip("Awaiting Tooth Subsets publication")
    doc = json.loads(b.RECEIPT.read_bytes())
    proof = json.loads(b.PROOF.read_bytes())
    docs, pins, settings = b.plans()
    assert m.require(docs, pins) == docs["plan"]
    assert len(settings) == len(m.PLANS)
    assert doc["counts"] == proof["counts"] == m.sizes()
    assert doc["sha256"] == proof["dataset"]
    for record in (b.details(), m.summary(docs)):
        m.audit.expect(proof, **record)
