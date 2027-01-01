"""Exercise the actual Arrow schemas and historical operating conditions."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import brake_archive as b

a, m, d = b.repeat, b.m, b.d


def again(table):
    out = pa.BufferOutputStream()
    pq.write_table(table, out, compression="zstd", row_group_size=127)
    return pq.read_table(out.getvalue(), use_threads=False).to_pylist()


def current(names):
    return {key: json.loads(b.sources()[m.PLANS[key] + ".json"].read_bytes()) for key in names}


def test_round_trip_original_contacts():
    docs = current(("history", "original", "controls", "service"))
    lab, _, _ = b.prior.stock()
    rows = b.bounded(b.launches(docs, lab, True), b.LAUNCH)
    assert len(rows) == 1280
    replay = again(rows)
    names = [a.ref]
    original = docs["original"]["drawings"][a.ref]
    entries = a.reconstruct(replay, names, {a.ref: original}, docs["service"])
    assert d.stamp(entries) == a.REFERENCE_TRACES
    actual = a.reference_band(original, entries, docs["service"])
    v = a.physical.outcomes(actual)
    a.expect(v, **docs["controls"]["wheels"][a.ref]["actual"])
    assert v["robust"] == 81 and v["score"] == 0.40465951171875
    assert sum(r["passed"] for r in replay) == 1082
    for bad in (replay[:7], list(reversed(replay)), [dict(replay[0], work_eV=0), *replay[1:]]):
        with pytest.raises(ValueError):
            a.reconstruct(bad, names, {a.ref: original}, docs["service"])


def test_arrow_schemas_keep_masks_original_words_and_payoffs():
    policy = json.loads(m.p.CFG.read_bytes())["encoding"]
    draft = "21X1011122020Y31"
    full = (1 << 128) - 1
    states = {}
    for i, w in enumerate(d.choices(draft)):
        mask = full if i else 0
        states[w] = m.scores.Result(
            (mask,) * 5, np.full((mask.bit_count(), 3), 5_000_000, np.int64), "a" * 64
        )
    batch = [m.screen(w, r) for w, r in states.items()] * 17
    data = b.bounded(iter(batch), b.TRIAL)
    assert data.column("drawing").num_chunks == 2
    assert again(data) == batch
    assert m.recover(batch[1]).summary()["credit"] == 128_000_000
    q = m.question("train", 0, draft, policy)
    loss = m.payoff("train", 0, draft, states)
    assert again(b.bounded([q], b.QUESTION)) == [q]
    assert again(b.bounded([loss], b.GAME)) == [loss]
    assert again(b.bounded(m.starts(), b.START)) == list(m.starts())
    rng = np.random.default_rng(0)
    logits = {k: rng.normal(size=(120, 32)).astype(np.float32) for k in m.p.names()}
    expected = list(m.readout("repeat", logits))
    assert again(b.bounded(expected, b.OUTPUT)) == expected
    probs = [m.p.SCALE] + [0] * 15
    decisions = [
        dict(
            id=q["id"], role="designer", player="base", marker=0, answer="00", probabilities=probs
        ),
        dict(id=q["id"], role="designer", player="zero", marker=0, answer="00", probabilities=[]),
    ]
    assert again(b.bounded(decisions, b.MOVE)) == decisions


def test_packaging_inputs():
    assert len(m.PLANS) == len(set(m.PLANS.values())) == 22
    assert len(b.sources()) == 25
    assert len(b.RAW) == 8
    assert all(".local" not in k for k in b.sources())
    assert m.sizes(26, 2)["readouts"] == dict(train=36480, test=9120, repeat=2280)
    assert sum(d.DRAWINGS.values()) * 640 == 25_298_560
    assert a.decide.COUNT * sum(d.SIZES.values()) == 1_532_160
    with pytest.raises(ValueError):
        b.tape({}, "plan", 32)


def test_manifests_on_release():
    if not b.RECEIPT.exists() or not b.PROOF.exists():
        pytest.skip("Pending Five Brakes export")
    doc = json.loads(b.RECEIPT.read_bytes())
    proof = json.loads(b.PROOF.read_bytes())
    docs, pins, settings = b.plans()
    a.require(docs, pins)
    assert len(settings) == 22
    assert doc["counts"] == proof["counts"] == b.counts(docs)
    assert doc["sha256"] == proof["dataset"]
    for rec in [b.details(), a.summary(docs)]:
        a.expect(proof, **rec)
