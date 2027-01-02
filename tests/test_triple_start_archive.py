"""Check the model and launch tables against the archived requests and simulation evidence."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import triple_start_archive as a

m, q = a.m, a.m.queries


def roundtrip(table):
    stream = pa.BufferOutputStream()
    pq.write_table(table, stream, compression="zstd", row_group_size=127)
    return pq.read_table(stream.getvalue(), use_threads=False).to_pylist()


def test_forecast_archive():
    if not q.READOUT.exists():
        pytest.skip("Awaiting filed predictions")
    docs = {
        k: json.loads(f.read_bytes())
        for k, f in {"choices": q.READOUT, "tokens": q.TOKEN, "plan": m.rules.PLAN}.items()
    }
    raw = m.d.read(q.RAW, docs["choices"]["raw"], m.paired.LIMIT, packed=True)
    scores = m.forecasts(docs, raw)
    items = a.game(docs["plan"], docs["tokens"], q.examples(), scores)
    tables = {(k, p): roundtrip(t) for k, p, t in items}
    assert all(m.COUNT[k][p] == len(r) for (k, p), r in tables.items())
    restored = m.restore(v for mode in q.MODES for v in tables["logits", mode])
    assert raw == restored
    values = m.forecasts(docs, restored)
    assert all(np.array_equal(values[k], scores[k]) for k in q.DESIGNERS)
    tables["logits", "examples"][0]["one"][0] += 4
    with pytest.raises(ValueError):
        m.forecasts(docs, m.restore(v for mode in q.MODES for v in tables["logits", mode]))


def test_previous_trial():
    plan = m.rules.settings()
    raw = m.d.read(q.old.RAW, plan["sources"][str(q.old.RAW)], 36_000_000, packed=True)
    key = sorted(raw)[7]
    entries = {tuple(r["key"]): r for r in raw[key]}
    source = {key: [entries[j] for j in m.rules.JOBS]}
    service = json.loads(a.sources()["rules-five-loads.json"].read_bytes())
    lab, _, _ = a.tables.prior.stock()
    wheels = roundtrip(a.tables.bounded(m.wheels(lab, [key]), a.old.WHEEL))
    records = roundtrip(a.tables.bounded(m.measurements(source, wheels, service), a.earlier.LAUNCH))
    actual, lookup = m.recover(records, wheels, service)
    m.expect(actual, source)
    assert sum(m.contacts.frames(lab, list(lookup), lookup).values()) == 6
    head = records[0]
    for bad in [
        dict(head, passed=not head["passed"]),
        dict(head, step_fs=20.0),
        dict(head, closest_record=None),
        dict(head, brake_pN_nm=920.375),
        dict(head, start=2),
    ]:
        with pytest.raises(ValueError):
            m.recover([bad, *records[1:]], wheels, service)


def test_complete_comparison():
    if not q.RESULT.exists():
        pytest.skip("Awaiting paired grades")
    docs, pins, _ = a.plans()
    words = m.require(docs, pins)
    assert len(words) == 512
    for k in (
        "trials",
        "plan",
        "rules",
        "choices",
        "fit",
        "tokens",
        "method",
        "earlier",
        "recipe",
        "service",
    ):
        with pytest.raises(ValueError):
            m.require(docs, pins | {k: "0" * 64})
    records = m.d.read(m.rules.RAW, docs["trials"]["archive"], 22_000_000, packed=True)
    stats = m.compare(docs, records)
    assert stats["primary"] == docs["result"]["primary"]
    for part, n in m.COUNT["grades"].items():
        expected = [r for k, r in m.cases(docs, records) if k == part]
        received = roundtrip(a.tables.bounded(expected, a.GRADE))
        assert len(received) == n and expected == received
        for mode in q.MODES:
            for name in q.VOTES:
                key = mode + "_" + name
                assert all(row[key] == (row[key + "_margin"] > 0) for row in received)
    if a.RECEIPT.exists():
        receipt = json.loads(a.RECEIPT.read_bytes())
        assert all(receipt[k] == v for k, v in a.details().items())
