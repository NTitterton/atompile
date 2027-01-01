"""Recover the actual contact records from the portable launch table."""

from __future__ import annotations

import json
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import tolerance_archive as t

m = t.m


def test_plans():
    docs, pins, items = t.plans()
    assert items.num_rows == 10 and pins == m.PINS
    assert len(m.require(docs, pins)) == 8
    with pytest.raises(ValueError):
        m.require(docs, pins | {"second": pins["primary"]})
    with pytest.raises(ValueError):
        m.require(docs | {"nominal": docs["primary"] | {"kernels": {}}}, pins)
    raw = t.details()["raw"]
    for name in m.RAW:
        assert raw[m.PLANS[name] + ".json.gz"] == docs[name]["archive"]


@pytest.fixture(scope="module")
def recovered():
    docs, items = t.make()

    class Output(dict):
        def batches(self, kind, split):
            yield from self[kind, split].to_batches(max_chunksize=211)

    out = Output()
    for name, split, table in items:
        data = pa.BufferOutputStream()
        pq.write_table(table, data, compression="zstd", row_group_size=211)
        out[name, split] = pq.read_table(data.getvalue(), use_threads=False)
    return docs, out


def test_complete(recovered):
    docs, payload = recovered
    # The driver and cut atoms are read back through the published Arrow reader.
    result = m.replay(payload)
    assert result["wheels"] == 8 and result["launches"] == 10240
    assert result["steps"] == 3467520000
    assert result["status"] == dict(completed=10240, passed=8559, over_budget=0)
    assert result["failures"] == dict(settled=908, support=797, clearance=688, throughput=6)
    assert result["split"] == 195
    assert result["results"] == m.summary(docs)
    q = m.contrast(payload, "previous", "cold")
    assert (q["before"], q["after"], len(q["common"]), len(q["gains"]), len(q["losses"])) == (
        71,
        78,
        64,
        14,
        7,
    )
    out = m.contrast(payload, "previous", "cold", [925])
    assert out["gains"] == [31, 63] and out["losses"] == [30]
    assert len(list(m.flights(payload, "cold", start=63))) == 10
    assert [item["passed"] for item in m.flights(payload, "cold", start=63, brake=925)] == [
        True,
        True,
    ]
    assert not any(item["passed"] for item in m.flights(payload, "previous", start=63, brake=925))


def test_raw_flags(recovered):
    _, payload = recovered
    results = {}
    failures = Counter()
    for item in payload["launches", "measured"].to_pylist():
        raw = json.loads(item["record"])
        k = (item["drawing"], item["step_fs"], item["brake_pN_nm"], item["start"])
        assert k not in results
        causes = raw["failures" if item["drive"] == "torque" else "failed"]
        failures.update(causes)
        assert item["failures"] == causes
        assert raw["admissible"] is (not causes)
        assert item["supply_eV"] == raw["positive_work_ev"] + max(0, -raw["delta_energy_ev"])
        assert item["passed"] is (not causes and item["supply_eV"] <= 80)
        results[k] = item["passed"]
    assert sum(results.values()) == 8559 and len(results) == 10240
    assert len(failures) == 4
    for row in payload["coverage", "results"].to_pylist():
        for k, label in [(5, "at_5fs"), (1.25, "at_1p25fs")]:
            val = sum(
                1 << j
                for j, v in enumerate(m.LEVELS)
                if results[row["drawing"], k, v, row["start"]]
            )
            assert row[label] == val


def test_reject_modification(recovered):
    docs, items = recovered
    rows = items["launches", "measured"][:8].to_pylist()
    drawings = m.require(docs, m.PINS)
    for bad in (
        rows[:7],
        rows[::-1],
        [dict(rows[0], passed=not rows[0]["passed"])] + rows[1:],
        [dict(rows[0], steps=True)] + rows[1:],
        [dict(rows[0], start=128)] + rows[1:],
    ):
        with pytest.raises(ValueError):
            next(m.rebuild(bad, docs, drawings))
    with pytest.raises(ValueError):
        m.streams([], docs, drawings)
