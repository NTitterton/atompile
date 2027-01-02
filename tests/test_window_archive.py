"""Verify the original templates, source digests and nested Parquet launch fields."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import window_archive as b

m = b.m


def table(t):
    block = pa.BufferOutputStream()
    pq.write_table(t, block, compression="zstd", row_group_size=19)
    return pq.read_table(block.getvalue(), use_threads=False).to_pylist()


def test_tape_and_templates():
    assert len(b.sources()) == len(m.PLANS) + 3
    for k, v in m.PINS.items():
        assert b.digest(b.sources()[m.PLANS[k] + ".json"]) == v
    if not m.prior.RAW.is_file():
        pytest.skip("Finer Mount movements unavailable")
    path = b.sources()[m.PLANS["finer"] + ".json"]
    doc = json.loads(path.read_bytes())
    tape = b.io.read(m.prior.RAW, doc["archive"], 192 * 124_000, packed=True)
    assert m.stamp(tape) == doc["payload"]
    lookup = {m.source_key(a): n for a, n in m.schedule("reference")}
    for record, (key, _) in zip(tape, m.schedule("finer"), strict=True):
        ref = m.source_key(key)
        assert tuple(record["case"]) == ref[:-1] and record["launch"]["source_id"] == lookup[ref]


def test_unseated_and_sensor_shape(monkeypatch):
    k, _ = next(m.schedule("moved"))
    start = dict(id=3)
    release = dict(angle=None, field=None, error="No initial collision-free mesh")
    monkeypatch.setattr(m, "settings", lambda *_: {})
    monkeypatch.setattr(m.test, "setup", lambda *_: {})
    row, score = m.split(k, start, release, None)
    assert score["first_failure"] == 0 and score["steps"] == 0
    assert not row["seated"] and row["faults"] == [["unseated"]]
    rows = table(b.g.table([row], b.LAUNCH))
    assert rows == [row] and m.recover(rows[0]) == (release, None)
    with pytest.raises(ValueError):
        m.split(k, start, release, {"steps": 0})


def test_earlier_tables_if_present():
    archive = Path(os.environ.get("ATOMPILE_SPLIT_TOLERANCE", b.original.FOLDER))
    if not (archive / "manifest.json").is_file():
        pytest.skip("Download Split Tolerance to replay the earlier launch records")
    docs = {
        k: json.loads(b.sources()[v + ".json"].read_bytes())
        for k, v in m.PLANS.items()
        if k != "result"
    }
    rotors, starts, templates, first = b.reference(archive, docs["child"]["drawings"])
    parts = m.original.shapes(table(rotors), docs["child"]["drawings"])
    assert templates == m.template_map(table(starts), parts, docs["child"]["drawings"])
    seats = {}
    scores = m.check_part("reference", table(first), templates, seats, None)
    extra = b.additional(docs, templates, "finer")
    launches = table(extra)
    fine = m.check_part("finer", launches, templates, seats, docs["finer"])
    assert len(seats) == 96 and sum(v["ok"] for v in scores.values()) == 373
    assert len(fine) == 192 and sum(v["ok"] for v in fine.values()) == 188
    launches[-1]["id"] += 1
    with pytest.raises(ValueError):
        m.check_part("finer", launches, templates, seats, docs["finer"])
