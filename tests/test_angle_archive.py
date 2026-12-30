"""Verify all phase and load indices, signed errors, masks and Arrow encodings."""

import hashlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import angle_archive as f

r = f.api


def parquet(table):
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd", row_group_size=117)
    return pq.read_table(pa.BufferReader(sink.getvalue()), use_threads=False)


def job(k, data):
    return r.index(k, 10, hashlib.sha256(data).hexdigest())


def test_test_panel():
    scopes = tuple([(0, 15), (12,), (3,)] * 85 + [(9, 10, 11)])
    n = sum(4 ** len(q) for q in scopes)
    ticks = np.arange(-n * 18, n * 18, dtype="<i4").reshape(-1, 36)
    panel = r.c.Panel("test", scopes, ticks)
    meta = job("settings", panel.pack())
    table = parquet(f.to_panel(meta, panel))
    assert r.unpack(table, meta).pack() == panel.pack()
    assert table["turn128"].to_pylist() == list(range(2, 2048, 8))
    with pytest.raises(ValueError):
        r.unpack(table.slice(0, 255), meta)
    with pytest.raises(ValueError):
        r.unpack(table, dict(meta, phase=3))
    with pytest.raises(ValueError, match="Signed"):
        r.unpack(table, dict(meta, sha256="0" * 64))
    with pytest.raises(ValueError, match="width"):
        r.unpack(table.set_column(3, "ticks", table["ticks"].cast(pa.list_(pa.int64()))), meta)
    with pytest.raises(ValueError, match="width"):
        r.unpack(
            table.set_column(3, "ticks", pa.array([[1]] * 256, type=pa.list_(pa.int32()))), meta
        )


def test_pair_panel():
    n = 2 * 1024 * 74
    data = np.arange(-n // 2, n // 2, dtype="<i4").reshape(2, 1024, 74)
    data[0, 0, 0] = r.c.MIN
    meta = job("mounts", data.tobytes())
    table = parquet(f.to_pair(meta, data))
    fresh = r.unpack_pair(table, meta)
    assert np.array_equal(fresh, data) and not fresh.flags.writeable
    with pytest.raises(ValueError, match="Different"):
        f.to_pair(meta, data[:, :, ::-1])
    with pytest.raises(ValueError):
        r.unpack_pair(table.set_column(1, "word", pa.array([r.WORDS[1]] * 2048)), meta)
    with pytest.raises(ValueError):
        r.unpack_pair(table, dict(meta, site=11))
    with pytest.raises(ValueError):
        f.to_pair(meta, data.astype(np.int64))
    with pytest.raises(ValueError):
        r.unpack_pair(table, dict(meta, loads=meta["loads"][::-1]))


def test_matches_independent_results():
    rng = np.random.default_rng(445)
    phases = [
        r.c.Panel("test", ((3,),) * 256, rng.integers(-10000, 10001, size=(1024, 36), dtype="<i4"))
        for _ in range(8)
    ]
    rows = [
        dict(id=i, scores={w: [r.phase_loss(a, w, i, set()) for a in phases] for w in r.WORDS})
        for i in range(15)
    ]
    assert f.verify_readouts(phases, rows, set()) == 30
    rows[8]["scores"][r.WORDS[0]][6][5] += 1
    with pytest.raises(ValueError, match="phase"):
        f.verify_readouts(phases, rows, set())


@pytest.mark.skipif(not f.PROOF.is_file(), reason="Waiting for both angle studies")
def test_signed_archive():
    receipt = f.m.s.verify_file(f.RECEIPT, f.digest(f.RECEIPT))
    audit = f.m.s.verify_file(f.PROOF, f.digest(f.PROOF))
    assert receipt["sha256"] == audit["dataset"]
    assert receipt["counts"] == audit["counts"] == r.COUNTS
    assert all(receipt[k] == audit[k] == v for k, v in f.details().items())
    _, _, panels, pairs = f.context()
    assert audit["test_ticks"] == panels["readings"] + panels["original_readings"]
    assert audit["paired_ticks"] == pairs["contacts"] == 19_398_656
    assert audit["verified_choices"] == sum(len(v["scores"]) for v in f.result.read_outcomes())
