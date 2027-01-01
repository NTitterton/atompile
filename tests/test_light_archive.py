"""Parquet group boundaries and identical physical trials in more than one comparison."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_light_replay import DRIVER, blank, desc, mount, n

from nanollm.workshop import light_archive as a
from nanollm.workshop import light_drive as original


def copy(t):
    buf = pa.BufferOutputStream()
    pq.write_table(t, buf, compression="zstd", row_group_size=11)
    return pq.ParquetFile(pa.BufferReader(buf.getvalue())).read(use_threads=False)


def test_archive_names_and_structure():
    assert {p for p in a.sources() if p.endswith(".json") and p != "catalog.json"} == {
        v + ".json" for v in a.m.PLANS.values()
    }
    assert len(a.RAW) == 12
    assert len(set(a.MODULES)) == len(a.MODULES)
    assert len({p.__name__ for p in a.MODULES}) == len(a.MODULES)
    assert "initial_phase_teeth" not in a.reference.START.names
    assert not {"passed", "motion", "static"} & set(a.FINALIST.names)
    assert "passed" not in a.reference.SIGNAL.names
    assert "torque_pN_nm" in a.STATIC.names


def test_pack_physical_pairs_and_join_by_local_id():
    data = blank()
    grades, _, sha = a.replay.check(data, desc, mount, DRIVER)
    expected = list(a.replay.paired("bridges", n, grades))
    tables = {k: copy(t) for k, split, t in a.motions([(data, expected)])}
    assert set(tables) == {"starts", "trials", "signals", "intervals", "matched"}

    class Fixture:
        def batches(self, key, split):
            assert split == a.m.SPLIT
            return tables[key].to_batches(max_chunksize=7)

    db = Fixture()
    assert tables["matched"].to_pylist() == expected
    observed = list(a.m.shaft.records(db, a.m.SPLIT))
    assert a.replay.check(observed, desc, mount, DRIVER) == (grades, 0, sha)
    raw = {k: v for k, (_, v) in grades.items()}
    pairs = a.r.paired(n, raw)
    assert a.replay.contrast(pairs, 121998151, pairs, 122294479) == original.contrast(
        pairs, 121998151, pairs, 122294479
    )
    with pytest.raises(ValueError):
        a.replay.verify(
            "intact", desc, grades, sha, {"result": {"controls": {"intact": {"score": {}}}}}
        )
    control = {"name": "intact", "mass_mDa": 141525280}
    copy_grades = {("intact", *key[1:]): v for key, v in grades.items()}
    spec = {
        "result": {"controls": {"intact": {"score": a.d.aggregate(pairs, control["mass_mDa"])}}}
    }
    assert a.replay.verify("intact", control, copy_grades, sha, spec) == (pairs, None)
    spec["result"]["controls"]["intact"]["score"]["passing"] += 1
    with pytest.raises(ValueError, match="Reference starts"):
        a.replay.verify("intact", control, copy_grades, sha, spec)
    bad = tables["signals"].to_pylist()
    bad[0], bad[-1] = bad[-1], bad[0]
    tables["signals"] = a.table(bad, a.reference.SIGNAL)
    with pytest.raises(ValueError):
        list(a.m.shaft.records(db, a.m.SPLIT))


@pytest.mark.skipif(
    not a.FOLDER.is_dir(), reason="Load the Light Machines tables for offline replay"
)
def test_actual_archive():
    doc = json.loads(a.RECEIPT.read_bytes())
    db = a.m.evidence(a.FOLDER, sha256=doc["sha256"])
    report = a.replay.replay(db)
    assert report["candidates"] == 126 and report["matched"] == 224
    assert report["qualified"] == a.m.plans(db)["result"]["decision"]["qualified"]
    library = a.m.library(db)
    used = set()
    for start, trial, _, _ in a.m.shaft.records(db, a.m.SPLIT):
        name = start["drawing"]
        if name in used:
            continue
        pose = library.release(start, trial)
        if json.loads(trial["release_json"])["angle"] is None:
            assert pose is None
        else:
            assert pose.initial.shape == (sum(len(p.numbers) for p in library.pair(name)), 3)
        used.add(name)
    assert len(used) == 7
