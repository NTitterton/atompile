"""Parquet and geometry checks using only the locked spring and historical panels."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from nanollm.workshop import split_archive as a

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
    assert {p.__name__ for p in a.MODS} >= {
        "atompile.split_paths",
        "atompile.split_window",
        "atompile.split_drive",
        "atompile.split_loads",
        "atompile.light_replay",
    }
    assert len(a.RAW) == 7
    assert a.CARD.stem == m.NAME


def test_export_historical():
    files = {
        k: a.sources()[v + ".json"]
        for k, v in m.PLANS.items()
        if k not in ("forces", "drive", "window")
    }
    d = {k: json.loads(f.read_bytes()) for k, f in files.items()}
    h = {k: digest(f) for k, f in files.items()}
    # Only the final site lists are needed for this construction check.
    d["forces"] = dict(
        drawings={k: dict(removed=v["removed"]) for k, v in d["search"]["jobs"].items()}
    )
    _, blocks = a.history(d, h)
    db = Memory(blocks)
    assert len(db.data) == 9
    lab = m.library(db)
    index = db.data["wheels", "geometry"].to_pylist()
    assert len(index) == len({v["follower_sha256"] for v in index}) == 3864
    assert sum(v["visits"] for v in index) == 4760
    raw = a.repeat.reconstruct(db)
    plan = a.repeat.search(d, h, lab, raw)
    a.repeat.compare(db, "tickets", "search", m.tickets(plan))
    assert plan["solved"] == 4760
    assert len(list(m.tickets(plan))) == 36
    name = plan["tickets"]["grown-032-2"]["parent"]
    driver, wheel = lab.named(name)
    desc = dict(
        name=name,
        driver=driver.signature(),
        follower=wheel.signature(),
        mass_mDa=driver.mass_mDa + wheel.mass_mDa,
        composition=list(m.prior.composition(wheel)),
        moment_Da_A2=m.light.polar(wheel),
    )
    pair = m.installed(lab, {name: desc, m.window.PARENT: d["earlier"]["drawing"]})
    assert pair.pair(name)[1].signature() == desc["follower"]
    with pytest.raises(ValueError):
        pair.release(dict(id=7), dict(id=6))
    with pytest.raises(ValueError):
        m.installed(lab, {name: dict(desc, mass_mDa=1), m.window.PARENT: d["earlier"]["drawing"]})
    row = raw["grown-032-1"][0]["rows"][1]
    row["margin"]["parent"] += 1
    with pytest.raises(ValueError):
        a.repeat.search(d, h, lab, raw)


@pytest.mark.skipif(
    not (a.RECEIPT.is_file() and a.PROOF.is_file()), reason="Awaiting Split Gears archive"
)
def test_published():
    doc = json.loads(a.RECEIPT.read_bytes())
    proof = json.loads(a.PROOF.read_bytes())
    assert doc["sha256"] == proof["dataset"] and doc["counts"] == proof["counts"]
    assert doc["card"] == digest(a.CARD) and doc["package"] == digest(Path(a.__file__))
    assert proof["visits"] == 4760 and proof["unique"] == 3864 and proof["finalists"] == 17
    assert proof["signed"] == 256 and proof["paired"] * 2 == proof["launches"]
    if a.FOLDER.is_dir():
        from scripts.workshop import split_drive as runner

        assert a.check(a.FOLDER, doc["sha256"], runner) == proof


def test_distinct_index_receipt():
    proof = json.loads(a.GEOMETRY.read_bytes())
    assert proof["visits"] == m.COUNT and proof["unique"] == m.DISTINCT
    assert proof["search"] == digest(m.s.SEARCH) and proof["archive"] == digest(m.s.RAW)
    assert proof["protocol"] == m.window.PIN and proof["recipe"] == m.recipe.PIN
    assert proof["reader"] == digest(Path(m.__file__))
    assert m.joined.valid(proof["fingerprint"])
    counts = proof["per_mass"]
    assert sum(counts.values()) == 3864 and sorted(counts.values()) == [975, 1398, 1491]
    atoms = bonds = 0
    for loss in m.s.OFFSETS:
        c, h, cc, mass = m.s.formula(loss)
        n = counts[str(mass)]
        atoms += (c + h) * n
        bonds += (cc + h) * n
    assert proof["atoms"] == atoms == 38994972
    assert proof["bonds"] == bonds == 57680760
