"""Exercise the actual Arrow schemas and paired payoff tables."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import reward_archive as b

a, m, d = b.repeat, b.m, b.d


def again(table):
    out = pa.BufferOutputStream()
    pq.write_table(table, out, compression="zstd", row_group_size=127)
    return pq.read_table(out.getvalue(), use_threads=False).to_pylist()


def current(names):
    return {key: json.loads(b.sources()[m.PLANS[key] + ".json"].read_bytes()) for key in names}


def test_game_and_moves():
    docs = current(("practice", "encoding"))
    q = docs["practice"]["drawings"][0]
    sample = m.scores.Result((0,) * 5, np.empty((0, 3), np.int64), "9" * 64)
    fine = {w: {k: sample.pack() for k in m.r.STEPS} for w in d.choices(q)}
    coarse = dict.fromkeys(fine, sample)
    board = m.payoff(0, q, coarse, fine)
    assert again(b.bounded([board], b.GAME)) == [board]
    test = m.question("train", 0, q, docs["encoding"]["encoding"])
    assert again(b.bounded([test], b.QUESTION)) == [test]
    trials = list(b.records(fine, d.choices(q)))
    assert len(trials) == 32 and trials == again(b.bounded(trials, b.original.REFINEMENT))
    with pytest.raises(ValueError):
        list(b.records(fine, d.choices(q)[:-1]))
    edits = [
        dict(id=m.ident("test", 0), player="local", answer="02", probabilities=[]),
        dict(
            id=m.ident("test", 0),
            player="fine_fixed",
            answer="00",
            probabilities=[m.p.SCALE] + [0] * 15,
        ),
    ]
    assert again(b.bounded(edits, b.MOVE)) == edits


def test_sources():
    assert len(b.sources()) == len(m.PLANS) + 3
    assert set(b.RAW) == {"brake-training", "reward-fields", "reward-results", "reward-choices"}
    assert len(set(m.PLANS.values())) == len(m.PLANS)
    assert all(".local" not in k for k in b.sources())
    with pytest.raises(ValueError):
        b.tape({}, "plan")


def test_manifests_on_release():
    if not b.RECEIPT.exists() or not b.PROOF.exists():
        pytest.skip("Pending Reward Pairs export")
    doc = json.loads(b.RECEIPT.read_bytes())
    proof = json.loads(b.PROOF.read_bytes())
    docs, pins, settings = b.plans()
    a.require(docs, pins)
    assert len(settings) == len(m.PLANS)
    assert doc["counts"] == proof["counts"] == b.counts(docs)
    assert doc["sha256"] == proof["dataset"]
    for rec in [b.details(), a.summary(docs)]:
        a.expect(proof, **rec)
