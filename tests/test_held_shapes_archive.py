"""Check the Arrow layout for previously measured poses and new endpoint shards."""

from __future__ import annotations

import io
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import held_shapes_archive as w

a, q = w.api, w.q


def roundtrip(table):
    out = io.BytesIO()
    pq.write_table(table, out, compression="zstd")
    out.seek(0)
    return pq.read_table(out, use_threads=False)


@pytest.fixture(scope="module")
def reference():
    names, old = w.lab.inputs()
    roles = dict(learned=q.UNIFORM, search=q.INDEXED, league=None, local=None)
    seats = {k: row["record"]["rigid"] for k, row in old.items()}
    plan = dict(roles=roles, drawings=names, cases=w.lab.cases(roles, seats, old))
    return plan, old


@pytest.fixture(scope="module")
def parts(reference):
    plan, _ = reference
    return roundtrip(w.rotors(plan)).to_pylist()


def test_historical_arrows(reference, tmp_path):
    plan, known = reference
    table = w.table(plan, [], known, w.t.settings())
    recovered = roundtrip(table)
    assert recovered.equals(table)
    assert recovered.num_rows == 128
    rows = recovered.to_pylist()
    assert sorted({r["drawing"] for r in rows}) == sorted(q.REFERENCES)
    assert all(r["source_key"] and r["offset"] is None for r in rows)
    assert a.split(plan, w.t.settings(), rows) == ([], known)
    assert not list(w.states(tmp_path, recovered))


def test_rotor_shape_and_bonds(parts):
    assert [len(a.body(p).z) for p in parts] == [4518, 9362, 9362]
    assert all(r["anchors"] for r in parts)
    for p in parts:
        with pytest.raises(ValueError):
            a.body(dict(p, geometry_sha256="b" * 64))
        with pytest.raises(ValueError):
            a.body(dict(p, bond_index=[[1, 99999]]))
        with pytest.raises(ValueError):
            a.body(dict(p, anchors=[]))
        with pytest.raises(ValueError):
            a.body(dict(p, teeth=2))
    with pytest.raises(ValueError):
        a.body(dict(parts[1], id="../"))


def test_empty_and_misdirected_state(tmp_path, reference):
    plan, original = reference
    table = w.table(plan, [], original, w.t.settings())
    row = table.to_pylist()[0]
    with pytest.raises(ValueError):
        a.restore({}, row, {"key": row["key"]})

    def unpack(**fields):
        tbl = pa.Table.from_pylist([dict(row, **fields)], schema=w.OBS)
        return list(w.states(tmp_path, tbl))

    with pytest.raises(ValueError):
        unpack(offset=0)
    with pytest.raises(ValueError):
        unpack(offset=2, source_key=None)
    with pytest.raises(ValueError):
        unpack(offset=0, source_key=None, key="../escape")


def test_fresh_binary_checks(tmp_path, reference):
    plan, original = reference
    row = w.table(plan, [], original, w.t.settings()).to_pylist()[0]
    data = bytes(q.SITES * 48)
    key = row["key"]
    root = tmp_path / key
    root.mkdir()
    file = root / "state.bin"
    file.write_bytes(data)

    def fetch(sha):
        fresh = dict(row, source_key=None, state_sha256=sha, offset=0)
        return list(w.states(tmp_path, pa.Table.from_pylist([fresh], schema=w.OBS)))

    with pytest.raises(ValueError):
        fetch(row["state_sha256"])
    sha = w.digest(file)
    (part,) = fetch(sha)
    (unpacked,) = roundtrip(part).to_pylist()
    assert unpacked["key"] == key
    assert a.gear_states.packed(unpacked) == data
    file.write_bytes(data[1:])
    with pytest.raises(ValueError):
        fetch(sha)


def test_archive_matches_measured_report():
    if not q.REPORT.is_file():
        pytest.skip("Awaiting enrolled finalists and their two traversals")
    doc, groups = w.make()
    assert doc["requests"] == len(groups[-1][2])
    assert 1 <= doc["audited"] <= doc["new"]
    if w.RECEIPT.exists():
        receipt = json.loads(w.RECEIPT.read_bytes())
        assert all(receipt[k] == v for k, v in w.details().items())
        assert receipt["counts"] == a.counts(len(doc["results"]["coverage"]), doc["audited"])
