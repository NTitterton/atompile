"""Exercise the Arrow columns and all 21 original atom identities."""

import json
from pathlib import Path

import pytest

from atompile.snapshot import Snapshot
from nanollm.workshop import trim_repair_archive as a

m = a.m


def test_prompts_and_spring_grades():
    d, _, docs = a.plans(partial=True)
    assert len(docs) == 9 and len(m.PLANS) == 14
    assert set(a.DOCS) | {"rules-" + k for k in a.RULES} == set(m.PLANS.values())
    assert len(set(a.MODS)) == len(a.MODS)
    rows = list(m.options(d))
    assert a.g.table(rows, a.OPTION).to_pylist() == rows
    assert len([r for r in rows if r["measured"] is None]) == 240
    assert rows[42]["methods"] == ["prior", "estimate"]
    assert rows[42]["estimate_ppm"] == 93996
    assert rows[123]["methods"] == ["guided-league", "guided-direct"]


def test_every_atom_of_each_nominated_gear(tmp_path):
    if not a.f.parts.REFERENCE.is_file():
        pytest.skip("Need original parts")
    d, _, _ = a.plans(partial=True)
    driver, body = a.f.c.stock()
    rows = {}
    for name, (parent, i, uid) in m.selected(d).items():
        case = d["menu"]["cases"][parent]
        ids = m.task.game.edit(case["row"], i, d["plan"]["drawings"][parent]["removed"])
        cut = body.build(ids)
        desc = a.f.describe(a.f.Rig(name, a.f.parts.Mesh(driver, cut.part)))
        rows[name] = dict(
            **desc,
            removed=ids,
            caps=len(cut.caps),
            carbon_sha256=uid,
            center_change_A=cut.checks["center_change_angstrom"],
            parent=parent,
            move=i,
        )
    d["repairs"] = dict(drawings=rows)
    stock = a.geometry(d)
    assert len(stock) == 21 and sum(len(v["atomic_numbers"]) for v in stock.values()) == 206974
    pkg = a.Package(tmp_path / "trial")
    a.package.store(
        pkg, "rotors", "geometry", "geometry", a.g.table(stock.values(), a.g.earlier.ROTORS)
    )
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "test", "rotors", {})
    db = Snapshot(pkg.path)
    assert m.inventory(db, d) == stock
    rows["both-34-042"]["follower"] = "b" * 64
    with pytest.raises(ValueError):
        a.geometry(d)
    with pytest.raises(ValueError):
        m.inventory(db, d)


def test_full_results_after_archive():
    if not a.PROOF.is_file():
        pytest.skip("Need the Trim Repairs archive")
    doc = json.loads(a.PROOF.read_bytes())
    assert all(doc[k] == v for k, v in a.details().items())
    assert doc["counts"] == dict(m.counts(len(doc["selected"])), states=doc["states"])
    n = sum(doc["states"].values())
    assert 10091 * n <= doc["atom_records"] <= 10169 * n
    assert doc["rotor_atoms"] == 206974
    assert doc["launches"] == 256 * len(doc["selected"])
    assert doc["selected"] == json.loads(Path("reports/trim-service.json").read_bytes())["selected"]
    assert (
        doc["repaired"]
        == json.loads(Path("reports/trim-exchange.json").read_bytes())["decision"]["repaired"]
    )
