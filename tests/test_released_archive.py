"""Round-trip the tabular evidence independently of LAMMPS."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import released_archive as w

a = w.m


def rows(table):
    out = pa.BufferOutputStream()
    pq.write_table(table, out, compression="zstd", row_group_size=5)
    return pq.read_table(out.getvalue(), use_threads=False).to_pylist()


@pytest.fixture(scope="module")
def earlier():
    report = w.base.read(w.c.REPORT)
    data = w.d.read(w.c.RAW, report["archive_sha256"], w.c.LIMIT, packed=True)
    return report, data


def test_historical_pairs(earlier):
    report, data = earlier
    sample = pa.Table.from_pylist([a.close_pairs(row) for row in data["poses"]], schema=w.PAIRS)
    values = rows(sample)
    assert sum(r["count"] is None for r in values) == 2
    assert w.d.stamp([a.pair_record(row) for row in values]) == report["pose_sha256"]


def test_isolated_gear(earlier):
    report, data = earlier
    name = "S8"
    ref = data["controls"][name]["control"]
    table = pa.Table.from_pylist([w.state(name, "isolated", ref)], schema=w.STATES)
    (row,) = rows(table)
    body = a.h.body(w.earlier.rotors(w.base.read(w.h.q.PLAN)).to_pylist()[0])
    x = a.unpack(body, row, name, report["rotors"][name]["isolated"]["state_sha256"])
    assert x.shape == (4518, 6)
    row["forces_eV_A"][0][0] += 1e-4
    with pytest.raises(ValueError):
        a.unpack(body, row, name, ref["state_sha256"])


def test_after_release():
    if not w.r.REPORT.exists():
        pytest.skip("The 18 releases are in progress")
    docs = w.readouts()
    expected, archive = w.tables(*docs)
    assert expected["outcomes"] == docs[1]["counts"]
    assert expected["usable"] == 194 and expected["released"] <= 18
    for name, part, table in archive:
        assert len(rows(table)) == a.counts(expected["released"])[name][part]


def test_after_publication():
    if not w.RECEIPT.exists() or not w.PROOF.exists():
        pytest.skip("Waiting for the public dataset")
    receipt = json.loads(w.RECEIPT.read_bytes())
    audit = json.loads(w.PROOF.read_bytes())
    expected, _ = w.tables(*w.readouts())
    assert receipt["sha256"] == audit["dataset"] and audit["counts"] == a.counts(audit["released"])
    for k, v in {**w.details(), **expected}.items():
        assert audit[k] == v
