"""Serialization checks for the very small drawing and torque instruction set."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import rim_drawings as r


def test_serialization(tmp_path):
    stock, edits = r.stock()
    layouts = r.layouts()
    costs = r.contact_table()
    tables = [stock, edits, *layouts.values(), costs]
    restored = []
    for i, t in enumerate(tables):
        target = tmp_path / f"{i}.parquet"
        pq.write_table(t, target)
        got = pq.read_table(target, use_threads=False)
        assert t.equals(got)
        restored.append(got)
    a, b, x, y, z = restored
    lab = r.api.Rims(a.to_pylist(), b.to_pylist(), x.to_pylist() + y.to_pylist())
    test = r.rebuild(lab, z)
    assert len(test) == 5 and test["16"]["pattern"] == "3010100233132320"
    bad = costs.to_pylist()
    bad[1]["minus"][0] = None
    with pytest.raises(ValueError):
        r.rebuild(lab, pa.Table.from_pylist(bad, schema=r.COSTS))
