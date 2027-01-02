"""Finalists measured on three grids with old and new launches separated."""

from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import finalist_archive as b

m = b.m


def rows(table):
    block = pa.BufferOutputStream()
    pq.write_table(table, block, compression="zstd", row_group_size=17)
    return pq.read_table(block.getvalue(), use_threads=False).to_pylist()


def earlier():
    docs = {}
    for key, pin in m.PINS.items():
        path = b.sources()[m.PLANS[key] + ".json"]
        assert b.digest(path) == pin
        docs[key] = json.loads(path.read_bytes())
    return docs


def test_available_sources_and_prior_refinements():
    docs = earlier()
    drawings = {m.d.REFERENCE: docs["original"]["drawings"][m.d.REFERENCE]}
    docs["plan"] = {"drawings": {w: drawings.get(w) for w in m.ROLES}}
    assert len(b.sources()) == len(m.PLANS) + 3
    assert set(b.RAW) == {m.PLANS[k] for k in m.RAW}
    if not m.grid.earlier.RAW.exists():
        pytest.skip("Need the Brake Steps archive")
    table = b.original.bounded(b.refinements(docs, "prior"), b.original.LAUNCH)
    measured = rows(table)
    assert len(measured) == 421
    records, answers = m.third_parts(measured, drawings, docs["service"])
    assert m.d.stamp(records) == m.EARLY
    assert len(m.grid.jobs(sorted(m.ROLES), answers)) == 2779
    with pytest.raises(ValueError, match="Duplicate"):
        m.third_parts(measured[:1] * 2, drawings, docs["service"])
    changed = measured[0].copy()
    changed["passed"] = not changed["passed"]
    with pytest.raises(ValueError):
        m.third_parts([changed], drawings, docs["service"])
    with pytest.raises(ValueError):
        list(b.refinements(docs, "mixed"))


def test_partial_data_preserves_failed_steps():
    item = dict(
        drawing=m.grid.REF,
        role="uniform",
        start=127,
        opening=15,
        drive="torque",
        condition="cold_reverse",
        masks=[31, 26, 31],
        prior_mask=18,
        pattern="101",
        passed=False,
        before=False,
        supply_eV=[10.1, None, 12.9],
        uniform_eV=[5.4, None, 6.9],
    )
    assert rows(b.original.bounded([item], b.COVERAGE)) == [item]


def test_after_finalist_archive_release():
    if not b.RECEIPT.exists() or not b.PROOF.exists():
        pytest.skip("Awaiting Finalist Starts")
    doc = json.loads(b.RECEIPT.read_bytes())
    proof = json.loads(b.PROOF.read_bytes())
    docs, pins, settings = b.plans()
    assert m.require(docs, pins) == docs["plan"]
    assert len(settings) == len(m.PLANS)
    assert doc["counts"] == proof["counts"] == m.sizes()
    assert doc["sha256"] == proof["dataset"]
    for part in (b.details(), m.summary(docs)):
        m.expect(proof, **part)
