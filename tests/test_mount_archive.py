"""Round-trip the tolerance flags and inspect controls before a new archive exists."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.workshop import mount_archive as a

m = a.m


class Memory:
    def __init__(self, blocks):
        self.data = {}
        for name, part, t in blocks:
            sink = pa.BufferOutputStream()
            pq.write_table(t, sink, compression="zstd")
            copy = pq.read_table(pa.BufferReader(sink.getvalue()), use_threads=False)
            assert copy.equals(t)
            self.data[name, part] = copy

    def batches(self, k, part):
        return self.data[k, part].to_batches(max_chunksize=97)


def test_sources():
    assert set(a.sources()) == {k + ".json" for k in m.PLANS.values()} | {
        "catalog.json",
        "objects.csv",
        "Diamond_Machine_Parts.LICENSE",
    }
    assert len(set(a.MODS)) == len(a.MODS)
    assert {x.__name__ for x in a.MODS} >= {
        "atompile.split_mount",
        "atompile.split_tolerance",
        "atompile.shaft_trials",
    }
    assert len(a.RAW) == 3
    assert a.CARD.stem == m.NAME


def test_minimal_download():
    records = []
    for wheel in m.mount.WHEELS:
        for j, way in m.mount.STARTS:
            ok = wheel == m.mount.CHILD or j > 1
            records.append(
                dict(
                    drawing=wheel,
                    position=j,
                    direction=way,
                    minus=ok,
                    plus=True,
                    chosen=True,
                    step=False,
                    complete=ok,
                    min_work_eV=1.75 if ok else 0.0,
                    disagreed=0,
                )
            )
    db = Memory([("tolerance", m.SPLIT, a.g.table(records, a.TOLERANCE))])
    keys = m.coverage(db)
    assert len(keys[m.mount.PARENT]) == 28
    assert len(keys[m.mount.CHILD]) == 32


def test_reject_bad_rotors():
    prior = json.loads(m.mount.nominal.OUT.read_bytes())
    with pytest.raises(ValueError, match="Missing drive"):
        m.shapes([], prior["drawings"])
    with pytest.raises(ValueError, match="rotor"):
        m.shapes([dict(gear="unknown")], prior["drawings"])
    with pytest.raises(ValueError, match="Unknown"):
        a.simulate({}, dict(drawing="unknown"))


def test_setup_and_group_order():
    assert len(set(m.groups())) == 256
    first = next(m.groups())
    with pytest.raises(ValueError, match="Mismatched"):
        a.extract(None, None, [dict(key=["another"])], [first])


def test_released_tables():
    if not Path(a.RECEIPT).exists():
        pytest.skip("Split Tolerance receipt not available")
    doc = json.loads(a.RECEIPT.read_bytes())
    assert doc["counts"] == m.COUNT
    evidence, pins, plans = a.plans()
    assert m.require(evidence, pins) == evidence["test"]
    assert plans.num_rows == len(m.PLANS)
    assert all(doc[k] == v for k, v in a.details().items())
    assert doc["raw"] == {m.PLANS[k] + ".json.gz": evidence[k]["archive"] for k in m.RAW}
