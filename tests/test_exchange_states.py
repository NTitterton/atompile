"""Recover the six controls without reading changed drawing predictions."""

import hashlib

import numpy as np
import pyarrow as pa
import pytest

from nanollm.workshop import exchange_states as pack

h, d = pack.h, pack.db


def test_parent_records():
    known = h.p.read(pack.trial.SELECT)
    _, prior, recovery = pack.trial.baseline()
    group = list(h.parents(known))
    trials, readings = h.p.measurements(group)
    assert len(trials) == 6 and len(readings) == 102
    limits = h.p.settings()["sector-flex"]["limits"]
    for i, (t, ref) in enumerate(zip(trials.to_pylist(), known["parents"], strict=True)):
        points = readings.slice(i * 17, 17).to_pylist()
        obs = d.measurement(t, points)
        anchor, returned = d.original(*obs, limits)
        assert anchor == prior[t["id"]] and returned is ref["prior_return"]
        assert returned is recovery[t["id"]][1]
        with pytest.raises(ValueError):
            d.measurement(t, points[::-1])


def test_keep_partial(tmp_path):
    folder = tmp_path.resolve()
    (folder / "loads").mkdir()
    raw = np.zeros((4, 6), dtype="<f8").tobytes()
    sha = hashlib.sha256(raw).hexdigest()
    (folder / "loads" / "zero.bin").write_bytes(raw)
    hashes, items = h.prefix(folder, {"zero.bin": sha}, [2, 6], 4, folder)
    assert hashes == [sha] and items[0]["data"] == raw
    assert pa.array(items, type=h.PREFIX).to_pylist() == items
    assert h.prefix(None, {"zero.bin": sha}, [2, 6], 4, folder) == ([sha], [])
    for change in [{"2.500.bin": sha}, {"zero.bin": "0" * 64}]:
        with pytest.raises(ValueError):
            h.prefix(folder, change, [2, 6], 4, folder)


def test_new_exchanges():
    if not pack.trial.REPORT.exists():
        pytest.skip("Flexible exchange results are not yet published")
    ctx = h.context()
    tables = {(k, v): t for k, v, t in h.tables(ctx)}
    series, edits = h.series(ctx)
    assert len(series) == len(edits) + 6
    assert len(tables["nominations", "test"]) == 36
    for row in series:
        t = row.trial
        obs = d.measurement(t, row.scalar)
        assert (obs[0] is None) == (t["failure"] is not None)
