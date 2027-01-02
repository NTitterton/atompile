"""Exercise the Cut Contexts Arrow schemas and shared games."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import context_archive as b

a, m, d = b.repeat, b.m, b.d


def again(table):
    out = pa.BufferOutputStream()
    pq.write_table(table, out, compression="zstd", row_group_size=127)
    return pq.read_table(out.getvalue(), use_threads=False).to_pylist()


def current(names):
    return {key: json.loads(b.sources()[m.PLANS[key] + ".json"].read_bytes()) for key in names}


def test_portrait_and_game(monkeypatch):
    docs = current(("plan", "outer", "questions"))
    rows = b.forms(docs)
    store = {("starts", "settings"): list(m.prior.starts())}
    for split, forms in rows.items():
        records = again(b.bounded(b.questions(docs, split, forms), b.QUESTION))
        assert len(records) == 2 * len(forms)
        store["questions", split] = records
    monkeypatch.setattr(m.joined, "rows", lambda db, k, s: iter(db[k, s]))
    a.inputs(store, docs, rows)
    first = rows["train"][0]
    trial = m.prior.scores.Result((0,) * 5, np.empty((0, 3), np.int64), "a" * 64)
    sample = again(b.games([first], dict.fromkeys(d.choices(first), trial)))
    assert sample[0]["id"] == m.ident("train", 0) and sum(sample[0]["robust"]) == 0
    records[1]["markers"][0] += "x"
    with pytest.raises(ValueError):
        a.inputs(store, docs, rows)


def test_sources():
    assert len(b.sources()) == len(m.PLANS) + 3
    assert set(b.RAW) == {"brake-training", "reward-results", "outer-choices", "outer-scores"}
    assert len(set(m.PLANS.values())) == len(m.PLANS)
    assert all(".local" not in k for k in b.sources())
    with pytest.raises(ValueError):
        b.tape({}, "plan")


def test_manifests_on_release():
    if not b.RECEIPT.exists() or not b.PROOF.exists():
        pytest.skip("Pending Cut Contexts export")
    doc = json.loads(b.RECEIPT.read_bytes())
    proof = json.loads(b.PROOF.read_bytes())
    docs, pins, settings = b.plans()
    a.require(docs, pins)
    assert len(settings) == len(m.PLANS)
    assert doc["counts"] == proof["counts"] == b.counts(docs)
    assert doc["sha256"] == proof["dataset"]
    for rec in [b.details(), a.summary(docs)]:
        a.expect(proof, **rec)
