"""Table widths, joins and optional full-archive replay for Bridge Search."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from nanollm.workshop import bridge_archive as a

m = a.m


def parquet(table):
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    got = pq.read_table(pa.BufferReader(sink.getvalue()), use_threads=False)
    assert table.equals(got)
    return got


def test_sources():
    assert set(m.PLANS.values()) == set(a.DOCS) | {"rules-" + k for k in a.RULES}
    assert a.RAW == (
        "restored-paths-list",
        "bridge-logits",
        "bridge-rankings",
        "bridge-sample",
        "two-bridges",
    )
    assert set(a.sources()) == {k + ".json" for k in m.PLANS.values()} | {
        "catalog.json",
        "objects.csv",
        "Diamond_Machine_Parts.LICENSE",
    }
    assert len(a.MODS) == len(set(a.MODS))


def test_large_ids():
    record = dict(
        gear="b24-1772032",
        level=24,
        index=1772032,
        paths=[0, 2, 4, 7, 8, 14, 65, 71],
        status="imbalance",
        carbon_sha256=None,
        caps=None,
        drift_A=None,
    )
    assert parquet(a.table([record], a.INSPECTION)).to_pylist() == [record]
    v = dict(paths=[0, 2, 3, 4, 6, 55], status="imbalance")
    w = dict(
        paths=[0, 2, 3, 4, 6, 56],
        status="eligible",
        carbon_sha256="c" * 64,
        caps=401,
        drift_A=0.003,
        k_A2=None,
        margin=None,
    )
    x = dict(w, k_A2=[1.0] * 4, margin=-12_000_000_000)
    rows = list(m.training([v, w, x]))
    assert parquet(a.table(rows, a.TRAIN)).to_pylist() == rows


def test_scores():
    sample = dict(
        name="b24-1772032", carbon_sha256="f" * 64, k_A2=None, margin=None, axes=[-(10**9)] * 4
    )
    assert parquet(a.table([sample], a.MEASURE)).to_pylist() == [sample]
    prediction = dict(
        gear=sample["name"],
        level=24,
        index=1772032,
        paths=[0, 2, 6, 7, 9, 10, 72, 76],
        scores=[10**10] * 17,
        axes=[3] * 16,
    )
    assert parquet(a.table([prediction], a.FORECAST)).to_pylist() == [prediction]
    codes = np.array([[0, 1, 3, 4, 5, 8, 21, 67]], np.uint8)
    got = parquet(pa.table(m.columns(codes), schema=a.PROGRAM))
    assert got["fill_1"].to_pylist() == [47]


def test_real_interactions():
    if not m.b.INTERACTIONS.exists():
        pytest.skip("Waiting for the interaction table")
    from nanollm.workshop import bridge_prompts as original

    note = m.b.locked(digest(m.b.INTERACTIONS))
    rows = list(m.interactions(note))
    assert len(rows) == 4709 and sum(v["marker"] is not None for v in rows) == 1686
    assert parquet(a.table(rows, a.BASIS)).to_pylist() == rows
    prompts = list(m.question_rows(note))
    assert [v["prompt"] for v in prompts] == original.prompts(note)
    assert parquet(a.table(prompts, a.QUESTION)).to_pylist() == prompts


@pytest.mark.skipif(not a.RECEIPT.exists(), reason="Await published Bridge Search")
def test_record():
    from json import loads

    doc = loads(a.RECEIPT.read_bytes())
    check = loads(a.PROOF.read_bytes())
    assert doc["sha256"] == check["dataset"] and doc["counts"] == check["counts"]
    assert doc["card"] == digest(a.CARD)
    assert doc["package"] == digest(Path(a.__file__))
    assert check["programs"] == 2424022 and check["solves"] >= 3072
    if a.FOLDER.is_dir():
        assert a.check(a.FOLDER, doc["sha256"]) == check
