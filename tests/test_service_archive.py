"""Build partial views in memory and check the real archive once it is available."""

import json
from pathlib import Path

import pytest

from atompile.snapshot import Snapshot
from nanollm.workshop import service_archive as a

m = a.m


def test_inventory_and_registers(tmp_path):
    assert len(set(a.MODS)) == len(a.MODS)
    assert set(m.PLANS.values()) == set(a.DOCS) | {"rules-" + key for key in a.RULES}
    if not a.f.parts.REFERENCE.is_file():
        pytest.skip("Need original parts")
    d, pins, settings = a.plans(partial=True)
    assert len(settings) == 11
    assert set(m.GROUPS["lower"]).issubset(m.GROUPS["crossed"])
    with pytest.raises(ValueError):
        m.check(d, dict(pins, controls=pins["prediction"]))
    stock, parents = a.geometry(d)
    d["parents"] = {"drawings": parents}
    pkg = a.Package(tmp_path / "trial")
    draws = a.g.table(stock.values(), a.g.earlier.ROTORS)
    a.package.store(pkg, "rotors", "geometry", "geometry", draws)
    earlier = a.read("tooth-motion", d["uniform"])
    # Use a second real uniform pattern as a stand-in before the indexed trial is public.
    second = "1" * 16
    word = m.grid.PROGRAMS["indexed"]
    key = m.grid.CONTROL + "-indexed"
    d["fixture"]["drawings"][key] = d["controls"]["drawings"][second]["drawing"]
    renamed = [
        dict(key=[*r["key"][:2], word], records=r["records"])
        for r in earlier
        if r["key"][2] == second
    ]
    panel = m.low_groups(dict(uniform=earlier, indexed=renamed))
    grid = m.matrix(d, "lower", panel)
    for table, records, schema in (
        ("launches", m.launches(panel, grid), a.LAUNCH),
        ("paired", m.decisions(grid), a.PAIR),
    ):
        data = a.g.table(records, schema)
        a.package.store(pkg, table, "lower", "lower", data)
    old = m.parents(d)
    loads = list(m.signed(old))
    assert loads == a.g.table(loads, a.g.LOADS).to_pylist()
    score = list(
        m.scores_table(
            d,
            {
                "parents": {k: grid[key] for k in parents},
                "crossed": {k: grid[key] for k in m.grid.NAMES},
            },
            {"parents": old, "crossed": {k: old["free-92"] for k in m.grid.NAMES}},
        )
    )
    assert len(score) == 54
    assert score == a.g.table(score, a.SCORES).to_pylist()
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "test", "paired", {})
    db = Snapshot(pkg.path)
    d["fixture"] = json.loads(Path("reports/crossed-gears-plan.json").read_bytes())
    assert m.inventory(db, d) == stock
    assert len(stock) == 19 and sum(len(row["atomic_numbers"]) for row in stock.values()) == 193262
    d["fixture"]["drawings"][key] = d["controls"]["drawings"][second]["drawing"]
    assert m.reconstruct(db, d, "lower") == grid
    assert sum(x["passed"] for x in m.paired(db, "lower") if x["gear"].endswith("uniform")) == 111
    d["fixture"]["drawings"][key]["follower"] = "0" * 64
    with pytest.raises(ValueError):
        m.inventory(db, d)


def test_service_archives():
    if not a.PROOF.exists():
        pytest.skip("Need the published service archive")
    doc = json.loads(a.PROOF.read_bytes())
    assert doc["launches"] == 5120
    assert doc["rotor_atoms"] == 193262
    assert doc["states"] == doc["counts"]["states"]["crossed"]
    assert 0 < doc["states"] <= 102 and doc["atom_records"] >= doc["states"] * 9362
    assert a.details()["scripts"] == doc["scripts"]
    primary = json.loads(Path("reports/crossed-gears.json").read_bytes())
    assert primary["primary"] == doc["primary"] and primary["transfers"] == doc["transfers"]
