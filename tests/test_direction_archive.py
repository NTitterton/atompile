"""Test faithful recovery from portable signed tables."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import direction_archive as d

t = d.api


def through_parquet(tab):
    stream = pa.BufferOutputStream()
    pq.write_table(tab, stream, row_group_size=1021)
    return pq.read_table(pa.BufferReader(stream.getvalue()), use_threads=False)


@pytest.mark.parametrize("name", t.GRIDS)
def test_recover_ticks(name):
    job = t.settings(name, 0, "3" * 16, 0, 0.0 if name in ("quarter", "refined") else -1.0)
    table = [[i, -i] * (len(job["loads"]) // 2) for i in range(job["size"])]
    table[-1][-1] = t.q.cost.MIN
    data = through_parquet(d.readings(job, table))
    assert t.unpack(data, job).tolist() == table
    turn = data["turn1024"]
    assert turn[0].as_py() == job["first"] and turn[-1].as_py() < 16384
    for modified in [
        data.slice(1),
        data.set_column(1, "delta_mA", pa.array([9] * len(data))),
        data.set_column(2, "turn1024", pa.array([0] * len(data))),
        data.set_column(3, "ticks", data["ticks"].cast(pa.list_(pa.int64()))),
    ]:
        with pytest.raises(ValueError):
            t.unpack(modified, job)


def test_grid_on_disk():
    lib = d.source.decode(d.source.RAW)
    parsed = through_parquet(d.contact_rows(lib))
    rows = [t.contact(r, i) for i, r in enumerate(parsed.to_pylist())]
    assert rows == lib
    assert t.q.inventory(rows)["readings"] == 500192
    assert t.question(24)["period"] == 16 and t.question(24)["per_pitch"] == 256
    top = t.solve((rows, d.source.blocked()))
    picked = json.loads(d.source.PICKS.read_text())["search"]["256"]["16"]
    assert (
        top["word"] == picked["word"]
        and top["combined"]["squared_ticks"] == picked["squared_ticks"]
    )


def test_audit():
    if not d.RECEIPT.exists():
        pytest.skip("Awaiting the data release")
    receipt = json.loads(d.RECEIPT.read_text())
    assert receipt["sources"] == {k: d.digest(v) for k, v in d.sources().items()}
    assert all(receipt[k] == v for k, v in d.details().items())
    assert receipt["counts"] == t.COUNTS
    proof = json.loads(d.PROOF.read_text())
    assert proof["dataset"] == receipt["sha256"]
    assert proof["verified_choices"] == 25 and proof["local"] == 500192
    assert proof["signed"] == dict(previous=4096, interpolated=57344, refined=344064, quarter=73728)
    assert proof["readings"] == 979424


def test_actual_transitions():
    report = json.loads(d.Path("reports/direction-changes.json").read_bytes())
    segments = report["changes"]
    assert report["library"] == d.digest(d.source.LIBRARY)
    assert report["runner"] == d.digest(d.Path("scripts/workshop/direction_changes.py"))
    assert report["software"] == d.a.modules(t, t.q, t.q.ring, d.source, d)
    assert len(report["roster"]) == 18
    assert len(segments) == 19
    assert t.selection(segments, 16, 0) == "0000000033000000"
    assert t.selection(segments, 16, 50) == "0011100033101000"
    assert t.selection(segments, 16, 60) == "1" * 16
    assert t.selection(segments, 1, 52) == "1" * 16
    assert t.selection(segments, 1, 51) == "0" * 16
    changes = [
        [k for k, (x, y) in enumerate(zip(r["word"], s["word"], strict=True)) if x != y]
        for r, s in zip(segments[2:], segments[3:], strict=False)
    ]
    assert [c for c in changes if len(c) != 1] == [[7, 8, 9]]
