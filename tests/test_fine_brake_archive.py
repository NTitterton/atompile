"""Verify precision of nested Arrow records and the complete export when available."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import fine_brake_archive as b

a, m, d = b.repeat, b.m, b.d


def again(table):
    out = pa.BufferOutputStream()
    pq.write_table(table, out, compression="zstd", row_group_size=127)
    return pq.read_table(out.getvalue(), use_threads=False).to_pylist()


def test_inputs():
    assert len(m.PLANS) == len(set(m.PLANS.values())) == 31
    assert len(b.sources()) == len(m.PLANS) + 3
    assert len(b.RAW) == 9
    assert "brake-training" not in b.RAW
    assert all(".local" not in k and ".." not in k for k in b.sources())
    assert sum(m.sizes()["pairs"].values()) * 1920 == 4264320
    assert sum(m.sizes()["launches"].values()) == 6400
    with pytest.raises(ValueError):
        b.tape({}, "roster", 32)


def test_rank_sums_survive_parquet():
    docs = {
        k: json.loads(b.sources()[m.PLANS[k] + ".json"].read_bytes()) for k in ("survey", "roster")
    }
    s = docs["survey"]
    records = list(m.rankings(docs["roster"]["order"], s["tables"], s["prior"] | s["nominations"]))
    assert again(b.original.bounded(records, b.RANK)) == records
    for name in ("reference_micro_eV", "candidate_micro_eV"):
        assert b.RANK.field(name).type.value_type.value_type == pa.int64()
        assert max(max(v) for r in records for v in r[name]) > 20_000_000_000


def test_archived_pairs():
    docs = {
        k: json.loads(b.sources()[m.PLANS[k] + ".json"].read_bytes()) for k in ("fine", "repeat")
    }
    data = b.tape(docs, "fine", d.LIMIT)
    earlier = dict(b.tape(docs, "repeat", 36_000_000))
    items = [
        m.Pair(
            w, *(m.score.Result.unpack(q) for q in (earlier[w], data[w]["5fs"], data[w]["1.25fs"]))
        )
        for w in sorted(data)
    ]
    table = b.original.bounded((i.row() for i in items), b.PAIR)
    assert len(items) == 26 and items[0].joint["robust"] == 78
    for item, rec in zip(items, again(table), strict=True):
        assert m.recover(rec).row() == item.row()
        assert sum(item.start(j)["numerator"] for j in range(128)) == rec["joint"]["credit"]
        assert sum(item.start(j)["both"] for j in range(128)) == rec["joint"]["robust"]


def test_manifests_on_release():
    if not b.RECEIPT.exists() or not b.PROOF.exists():
        pytest.skip("Pending Fine Brakes export")
    doc = json.loads(b.RECEIPT.read_bytes())
    proof = json.loads(b.PROOF.read_bytes())
    docs, pins, settings = b.plans()
    a.require(docs, pins)
    assert len(settings) == len(m.PLANS)
    assert doc["counts"] == proof["counts"] == m.sizes()
    assert doc["sha256"] == proof["dataset"]
    for rec in [b.details(), a.summary(docs)]:
        a.expect(proof, **rec)
