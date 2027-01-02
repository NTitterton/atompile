"""Exercise the actual Arrow schemas and two independent option lists."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import permutation_archive as b

a, m, d = b.repeat, b.m, b.d


def again(table):
    out = pa.BufferOutputStream()
    pq.write_table(table, out, compression="zstd", row_group_size=127)
    return pq.read_table(out.getvalue(), use_threads=False).to_pylist()


def current(names):
    return {key: json.loads(b.sources()[m.PLANS[key] + ".json"].read_bytes()) for key in names}


def test_arrow_types():
    docs = current(["encoding", "questions", "plan"])
    for split, drawings in b.forms(docs).items():
        rows = b.questions(docs, split, drawings)
        small = [next(rows) for _ in range(9)]
        assert again(b.bounded(iter(small), b.QUESTION)) == small
    raw = np.tile(np.arange(32, dtype=np.float32), (1440, 1))
    iterator = m.readout(dict.fromkeys(m.ballot.PLAYERS, raw))
    rows = [next(iterator) for _ in range(153)]
    assert again(b.bounded(iter(rows), b.OUTPUT)) == rows
    records = {
        w: m.scores.Result((0,) * 5, np.zeros((0, 3), np.int64), "a" * 64)
        for w in d.choices(drawings[0])
    }
    result = again(b.games("test", drawings[:1], records))
    assert result == [m.payoff("test", 0, drawings[0], records)]


def test_sources():
    assert len(b.sources()) == len(m.PLANS) + 3
    assert set(b.RAW) == {"brake-training", "shuffled-gears", "shuffled-choices"}
    assert len(set(m.PLANS.values())) == len(m.PLANS)
    assert all(".local" not in k for k in b.sources())
    with pytest.raises(ValueError):
        b.tape({}, "plan")


def test_manifests_on_release():
    if not b.RECEIPT.exists() or not b.PROOF.exists():
        pytest.skip("Pending Cut Permutations export")
    doc = json.loads(b.RECEIPT.read_bytes())
    proof = json.loads(b.PROOF.read_bytes())
    docs, pins, settings = b.plans()
    a.require(docs, pins)
    assert len(settings) == len(m.PLANS)
    assert doc["counts"] == proof["counts"] == b.counts(docs)
    assert doc["sha256"] == proof["dataset"]
    a.expect(
        proof,
        **b.details(),
        tests=480,
        readouts=m.ballot.READOUTS,
        gap=docs["results"]["primary"]["mean"],
        draws=docs["results"]["primary"]["sha256"],
    )
