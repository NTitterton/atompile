"""Table widths, joins and optional full-archive replay for Support Repairs."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from nanollm.workshop import support_archive as a

m = a.m


def parquet(table):
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    got = pq.read_table(pa.BufferReader(sink.getvalue()), use_threads=False)
    assert table.equals(got)
    return got


def test_sources():
    assert set(m.PLANS.values()) == set(a.DOCS) | {"rules-" + k for k in a.RULES}
    assert a.RAW == ("restored-paths-list", "restored-paths", "support-logits", "support-forces")
    assert set(a.sources()) == {k + ".json" for k in m.PLANS.values()} | {
        "catalog.json",
        "objects.csv",
        "Diamond_Machine_Parts.LICENSE",
    }
    assert len(a.MODS) == len(set(a.MODS))


def test_final_program():
    # 34,319 rows require more than a signed 16-bit identifier.
    source = [
        dict(
            id=34318,
            gear="restore-01-02-03-04-15-76",
            removed=[1, 2, 3, 4, 15],
            restored=76,
            partition="test",
            status="imbalance",
            carbon_sha256=None,
            caps=None,
            drift_A=None,
        )
    ]
    rows = parquet(a.table(source, a.PROGRAM))
    assert rows.to_pylist() == source
    label = dict(
        id=34318,
        gear=source[0]["gear"],
        carbon_sha256="a" * 64,
        k_A2=None,
        margin=None,
    )
    whole = dict(label, id=34317, k_A2=[710.12345678] * 4, margin=2**37)
    assert parquet(a.table([whole, label], a.SPRING)).to_pylist() == [whole, label]


def test_exact_arrays():
    rng = np.random.default_rng(938)
    sample = rng.integers(-(10**9), 10**9, (4, 4))
    sample[0, 0] = -(10**9)
    codes = [dict(id="test-002-0", margins=sample.tolist())]
    assert parquet(a.table(codes, a.TARGET)).to_pylist() == codes
    z = rng.normal(size=(19, 16, 20)).astype(np.float32)
    batch = m.g.pack(dict(zip(m.g.order(False), z, strict=True)), 16)
    values = list(m.readouts({"0": batch}, 4))
    assert parquet(a.table(values, a.READOUT)).to_pylist() == values


@pytest.mark.skipif(not a.RECEIPT.exists(), reason="Await published Support Repairs")
def test_record():
    from json import loads

    doc = loads(a.RECEIPT.read_bytes())
    check = loads(a.PROOF.read_bytes())
    assert doc["sha256"] == check["dataset"] and doc["counts"] == check["counts"]
    assert doc["card"] == digest(a.CARD)
    assert doc["package"] == digest(Path(a.__file__))
    assert check["programs"] == 34319 and check["signed"] >= 136
    assert check["designers"] == 16 and check["challengers"] == 15
    if a.FOLDER.is_dir():
        assert a.check(a.FOLDER, doc["sha256"]) == check
