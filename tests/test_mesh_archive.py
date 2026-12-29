"""Reject archive corruption and check the two independent offset spaces."""

import pyarrow as pa
import pytest

from nanollm.workshop import mesh_archive as m


def test_sources():
    files = m.sources()
    assert set(files) == set(
        (
            "rules-loaded-mesh.json",
            "rules-mixed-teeth.json",
            "mesh-control.json",
            "mesh-plan.json",
            "mesh-contact.json",
            "mesh-audit.json",
            "loaded-mesh.json",
            "tooth-patterns.json",
            "tooth-scan.json",
            "catalog.json",
            "objects.csv",
            "Diamond_Machine_Parts.LICENSE",
        )
    )
    assert len(set(files.values())) == len(files)


def test_calibration(tmp_path):
    pkg = m.Package(tmp_path / "tables")
    cfg = m.lab.settings()
    t = pa.Table.from_pylist(
        [
            dict(
                rules_json=m.encoded(cfg), results_json="{}", plan_sha256="", verification_sha256=""
            )
        ],
        schema=m.TASK,
    )
    rows = m.measurements("calibration")
    samples = pa.Table.from_pylist([dict(key="reference", panel="calibration")], schema=m.STATES)
    m.package.store(pkg, "rotors", "geometry", "geometry", m.rotors())
    m.package.store(pkg, "task", "practice", "practice", t)
    m.package.store(pkg, "measurements", "calibration", "calibration", rows)
    m.package.store(pkg, "states", "calibration", "calibration", samples)
    card = tmp_path / "card.md"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "Test", "measurements", {})
    db = m.api.Snapshot(pkg.path)
    with pytest.raises(ValueError, match="inventory"):
        m.api.evidence(pkg.path, sha256=db.sha256)
    lib = m.api.library(db)
    assert set(lib) == set(m.api.TARGETS)
    ((r, entry),) = m.api.sequence(db, "calibration")
    assert r == rows.to_pylist()[0] and entry == m.original("calibration")[0]
    with pytest.raises(ValueError, match="differ"):
        m.api.endpoint(db, r, shapes=lib)
    with pytest.raises(ValueError, match="differ"):
        m.recover(db, lib, "calibration")
    with pytest.raises(ValueError, match="Wrong panel"):
        next(m.states(tmp_path, "practice", rows))
    wrong = pa.Table.from_pylist([dict(r, offset=3)], schema=rows.schema)
    (tmp_path / "mesh-pilot").mkdir()
    (tmp_path / "mesh-pilot" / "reference.bin").write_bytes(bytes(15792 * 48))
    with pytest.raises(ValueError, match="offset"):
        next(m.states(tmp_path, "calibration", wrong))
    with pytest.raises(ValueError, match="atom state"):
        next(m.states(tmp_path, "calibration", rows))


def test_geometry():
    s8, *_ = m.rotors().to_pylist()
    with pytest.raises(ValueError, match="drawing"):
        m.api.Body.from_row(dict(s8, anchors=[5]))
    with pytest.raises(ValueError, match="bonds"):
        m.api.Body.from_row(dict(s8, bond_index=[[5, 6000]]))
    s8["positions_angstrom"][42][1] += 0.001
    with pytest.raises(ValueError, match="drawing"):
        m.api.Body.from_row(s8)
