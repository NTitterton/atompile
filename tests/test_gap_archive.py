"""Check the compact geometry and search tables before and after recording trials."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_gap_replay import proposal

from atompile.fetch import digest
from nanollm.workshop import gap_archive as a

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


def test_geometry(monkeypatch):
    every = m.index

    def sample(lab):
        all_rows = list(every(lab))
        return [next(x for x in all_rows if x["group"] == k) for k in m.s.GROUPS]

    monkeypatch.setattr(m, "index", sample)
    doc = a.verify_geometry(digest(m.s.SEARCH), reverse=True)
    assert doc["visits"] == doc["unique"] == 4
    assert len(doc["per_mass"]) == 4 and set(doc["per_mass"].values()) == {1}


def test_tables(monkeypatch):
    monkeypatch.setattr(a, "active", lambda: m.PLANS)
    paths = a.sources()
    assert paths["rules-two-atoms.json"] == m.s.CONFIG
    assert paths["refill-ballot-controls.json"] == m.contest.CONTROL
    assert paths["two-atoms.json"] == m.s.RESULT
    files = {
        k: paths[v + ".json"]
        for k, v in m.PLANS.items()
        if k not in ("forces", "controls", "votes")
    }
    d = {k: json.loads(f.read_bytes()) for k, f in files.items()}
    h = {k: digest(f) for k, f in files.items()}
    model = proposal()
    d["votes"] = model["votes"]
    d["forces"] = model["forces"]
    d["controls"] = {}
    monkeypatch.setattr(a.repeat, "ballots", lambda *args: None)
    _, blocks = a.history(d, h)
    db = Memory(blocks)
    assert len(db.data) == 11
    lab = m.library(db)
    index = db.data["wheels", "geometry"].to_pylist()
    assert len(index) == len({v["follower_sha256"] for v in index}) == d["search"]["trials"] == 243
    known = db.data["earlier", "geometry"].to_pylist()
    assert len(known) == 3395 and sum(row["measured"] for row in known) == 13
    raw = a.repeat.reconstruct(db)
    a.repeat.search(d, h, lab, known, raw)
    for key, rows in [
        ("cases", m.cases(d["questions"])),
        ("forecasts", m.forecasts(d["votes"])),
        ("tickets", m.tickets(d["votes"])),
    ]:
        a.repeat.compare(db, key, "search", rows)
    name = d["votes"]["tickets"]["restore"]["league"]
    driver, wheel = lab.named(name)
    desc = dict(
        name=name,
        driver=driver.signature(),
        follower=wheel.signature(),
        mass_mDa=driver.mass_mDa + wheel.mass_mDa,
        composition=list(m.prior.composition(wheel)),
        moment_Da_A2=m.light.polar(wheel),
    )
    ref = json.loads(a.repeat.motion.prior.OUT.read_bytes())["drawings"][m.REFERENCE]
    drawings = {name: desc, m.REFERENCE: ref}
    assert m.installed(lab, drawings).pair(name)[1].signature() == wheel.signature()
    desc["mass_mDa"] += 1
    with pytest.raises(ValueError):
        m.installed(lab, drawings)
    with pytest.raises(ValueError, match="prior search order"):
        a.repeat.search(d, h, lab, list(reversed(known)), raw)
    raw["restore"][0]["margin"] += 1
    with pytest.raises(ValueError):
        a.repeat.search(d, h, lab, known, raw)


def test_actual_forces():
    if not m.s.RESULT.exists():
        pytest.skip("Awaiting published load trials")
    if "drive" in a.active() and not a.repeat.motion.OUT.exists():
        pytest.skip("Waiting for published motion")
    d, h, _ = a.plans()
    assert a.repeat.dimensions(d)["loads"]["middle"] == 8 * len(d["forces"]["jobs"])
    a.repeat.election(d)
    a.repeat.ballots(d["questions"], h["questions"], d["votes"], d["controls"])
    h["parents"] = "b" * 64
    with pytest.raises(ValueError):
        a.repeat.require(d, h)


def test_published():
    if not (a.RECEIPT.is_file() and a.PROOF.is_file()):
        pytest.skip("Awaiting Gap Repairs archive")
    doc = json.loads(a.RECEIPT.read_bytes())
    proof = json.loads(a.PROOF.read_bytes())
    assert doc["sha256"] == proof["dataset"] and doc["counts"] == proof["counts"]
    assert doc["card"] == digest(a.CARD) and doc["package"] == digest(Path(a.__file__))
    assert proof["signed"] == proof["counts"]["loads"]["middle"]
    assert proof["paired"] * 2 == proof["launches"] in (0, 128)
    if a.FOLDER.is_dir():
        from scripts.workshop import refill_drive as runner

        assert a.check(a.FOLDER, doc["sha256"], runner) == proof
