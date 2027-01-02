"""Parquet and geometry checks using only the locked spring and historical panels."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from nanollm.workshop import second_archive as a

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
    assert len(m.PLANS) == 16 and len(a.sources()) == 19
    assert a.sources()["rules-second-split.json"] == m.s.CONFIG
    assert a.sources()["second-ballot-controls.json"] == m.contest.CONTROL


def test_geometry_entry_point(monkeypatch):
    """Run the public geometry audit with one physical check at each mass."""
    if not m.s.SEARCH.exists():
        pytest.skip("Awaiting the spring search")
    every = m.index

    def sample(lab):
        branches = {}
        for key, history in lab.histories.items():
            start = next(iter(history))
            assert history[start]["generation"] == 0
            branches[key] = {start: history[start]}
        return every(m.Library(lab.stock, lab.starts, branches))

    monkeypatch.setattr(m, "index", sample)
    verified = a.verify_geometry(digest(m.s.SEARCH))
    assert verified["unique"] == verified["visits"] == 3
    assert verified["atoms"] == sum(sum(m.s.formula(n)[:2]) for n in (7, 10, 14))
    assert verified["per_mass"] == {str(m.s.formula(n)[-1]): 1 for n in (7, 10, 14)}


def test_wide_and_precise():
    """A viable angle can exceed signed 16-bit microdegrees."""
    row = dict(
        drawing="wheel",
        carbon_sha256="f" * 64,
        loss=7,
        generation=0,
        turn=20,
        ancestor="c" * 64,
        margin=-4912345678,
        input_index=12,
        mass_mDa=121898031,
        nominal_pN_nm=1070,
        estimate_udeg=[32767, 32768, 39420, 40111, 42000, 39999, 99999, 20000],
    )
    second = dict(
        drawing="wheel",
        group="minus-7",
        method="fixed",
        rank=11,
        sign="04+",
        probability=0.99999994139,
    )
    db = Memory(
        [
            ("cases", "search", a.table([row], a.CASE)),
            ("forecasts", "search", a.table([second], a.FORECAST)),
        ]
    )
    assert list(m.joined.rows(db, "cases", "search")) == [row]
    assert list(m.joined.rows(db, "forecasts", "search")) == [second]


def test_export_historical():
    if not m.s.CHOICES.exists():
        pytest.skip("Awaiting published nominations")
    files = {
        k: a.sources()[v + ".json"] for k, v in m.PLANS.items() if k not in ("drive", "forces")
    }
    d = {k: json.loads(f.read_bytes()) for k, f in files.items()}
    h = {k: digest(f) for k, f in files.items()}
    d["forces"] = dict(jobs=a.repeat.nominees(d)["jobs"])
    _, blocks = a.history(d, h)
    db = Memory(blocks)
    assert len(db.data) == 11
    lab = m.library(db)
    index = db.data["wheels", "geometry"].to_pylist()
    assert len(index) == len({v["follower_sha256"] for v in index}) == d["search"]["trials"]
    raw = a.repeat.reconstruct(db)
    a.repeat.search(d, h, lab, raw)
    for k, v in [
        ("cases", m.cases(d["questions"])),
        ("forecasts", m.forecasts(d["votes"])),
        ("tickets", m.tickets(d["votes"])),
    ]:
        a.repeat.compare(db, k, "search", v)
    name = d["votes"]["tickets"]["minus-7"]["league"]
    driver, wheel = lab.named(name)
    desc = dict(
        name=name,
        driver=driver.signature(),
        follower=wheel.signature(),
        mass_mDa=driver.mass_mDa + wheel.mass_mDa,
        composition=list(m.prior.composition(wheel)),
        moment_Da_A2=m.light.polar(wheel),
    )
    drawings = {name: desc, m.s.START: d["earlier"]["drawings"][m.s.START]}
    assert m.installed(lab, drawings).pair(name)[1].signature() == wheel.signature()
    desc["mass_mDa"] += 1
    with pytest.raises(ValueError):
        m.installed(lab, drawings)
    row = raw["minus-10"][0]["rows"][0]
    row["ancestor"] = "a" * 64
    with pytest.raises(ValueError):
        a.repeat.search(d, h, lab, raw)


def test_published():
    if not (a.RECEIPT.is_file() and a.PROOF.is_file()):
        pytest.skip("Awaiting Second Gears archive")
    doc = json.loads(a.RECEIPT.read_bytes())
    proof = json.loads(a.PROOF.read_bytes())
    assert doc["sha256"] == proof["dataset"] and doc["counts"] == proof["counts"]
    assert doc["card"] == digest(a.CARD) and doc["package"] == digest(Path(a.__file__))
    assert proof["signed"] == proof["counts"]["loads"]["middle"]
    assert proof["paired"] * 2 == proof["launches"] == 128
    if a.FOLDER.is_dir():
        from scripts.workshop import second_drive as runner

        assert a.check(a.FOLDER, doc["sha256"], runner) == proof
