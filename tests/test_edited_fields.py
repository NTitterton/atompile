"""Round trips between the public drawings, contact grids and the original solver inputs."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import edited_fields as ef
from nanollm.gears import joint, parts


@pytest.fixture
def commands(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import check_edited_fields

    return check_edited_fields


def test_drawing_and_held_out_cuts(commands, tmp_path):
    pkg = Package(tmp_path / "public", link_large=False)
    tables = ef.geometry()
    for name, table in tables.items():
        commands.package.add(pkg, name, "train", table)
    assert len(tables["sites"]) == 149268
    assert len(tables["bonds"]) == 227214
    pkg.finish(
        commands.package.CARD,
        "Edited Fields",
        "programs",
        {k: commands.package.turn_live.CAD[k] for k in joint.KEYS},
    )
    db = Snapshot(pkg.path, sha256=digest(pkg.path / "manifest.json"))
    import check_release

    check_release.verify_files(pkg.path, db.sha256)
    bank = commands.drawings(db)
    assert len(bank.rotors) == len(ef.cutting()) == 16
    assert {s: ef.SPLIT.count(s) for s in ef.SPLIT} == dict(train=8, validation=2, test=5)
    for m, card in enumerate(tables["programs"].to_pylist()):
        assert card["program"] == m
        assert card["field_split"] == ef.SPLIT[m]
        assert card["driver_cut"] == 0 or card["follower_cut"] == 0
        assert (card["driver_cut"], card["follower_cut"]) == joint.catalog()[m]
        mesh = joint.pair(joint.catalog()[m])
        row = dict(
            program=m,
            input_teeth=0.25,
            tracking_teeth=-0.09,
            clock=3,
            span_angstrom=79.85,
            axial_angstrom=1.0,
        )
        a, b = bank.place(row)
        ref = mesh.place(mesh.poses(0.25, 3 - 0.09, 79.85, 1.0))
        for part, target in zip((a, b), ref, strict=True):
            np.testing.assert_array_equal(part.numbers, target.numbers)
            np.testing.assert_allclose(part.xyz, target.xyz, atol=1e-12, rtol=0)
        assert len(a) == card["driver_sites"] and len(b) == card["follower_sites"]
        np.testing.assert_array_equal(bank.mesh(m).driver.bonds, mesh.driver.bonds)
        np.testing.assert_array_equal(bank.mesh(m).follower.bonds, mesh.follower.bonds)
    for bad in (-1, True, 15):
        with pytest.raises(ValueError, match="program"):
            bank.mesh(bad)


def test_fields_reject_changed_addresses_and_hashes(commands, tmp_path):
    z = np.zeros(ef.SLAB, dtype=np.float32)
    z[1, 1, 1, 0] = -0.0
    key = 12, 3, 21
    t = ef.block(*key, z)
    assert len(t) == 13 * 192 * 49
    assert t["tracking_teeth"][1].as_py() == -23 * 0.015
    assert t["input_teeth"][49].as_py() == 1 / 12
    assert t["axial_angstrom"][49 * 192].as_py() == -5.0
    assert t["span_angstrom"][0].as_py() == 82.85
    assert ef.unpack(t, *key).tobytes() == z.tobytes()
    for bad in ((1, 3, 21), (12, 1, 21), (12, 3, 19)):
        with pytest.raises(ValueError, match="installation"):
            ef.unpack(t, *bad)
    with pytest.raises(ValueError, match="table"):
        ef.unpack(t.replace_schema_metadata({}), *key)
    with pytest.raises(ValueError, match="table"):
        ef.unpack(t.slice(1), *key)
    bad = t.set_column(0, "program", pa.nulls(len(t), type=pa.int8()))
    with pytest.raises(ValueError, match="installation"):
        ef.unpack(bad, *key)
    with pytest.raises(ValueError, match="field"):
        ef.block(*key, z.astype(float))
    for bad in ((15, 1, 0), (0, 2, 0), (0, 3, 25)):
        with pytest.raises(ValueError, match="address"):
            ef.address(*bad)
    path = tmp_path / "ref.npy"
    np.save(path, z, allow_pickle=False)
    commands.recover_slab(tmp_path, key, z, digest(path), "context")
    with pytest.raises(FileExistsError):
        commands.recover_slab(tmp_path, key, z, digest(path), "context")
    z[2, 2, 2, 0] = 1
    with pytest.raises(ValueError, match="bytes"):
        commands.recover_slab(None, key, z, digest(path), "context")


def test_independent_interactions_and_moment(commands):
    if not parts.LIBRARY.exists():
        pytest.skip("Build the contact kernel to compare nonbonded forces")
    for m in (0, 1, 11, 12, 14):
        mesh = joint.pair(joint.catalog()[m])
        for d in (77.6, 81.6, 120.0):
            pose = mesh.poses(1.5, -0.1, d, 0.0)
            z = mesh.contacts(pose)
            expect = commands.independent(mesh, d, pose)
            np.testing.assert_allclose(expect, z, atol=1e-9, rtol=1e-9)
            assert ef.balance(z.astype("f4"), d) < 1e-6
            if d == 120:
                assert np.array_equal(z, np.r_[np.zeros(6), [1000.0, 1000.0]])
            else:
                broken = z.copy()
                broken[2] += 100
                assert ef.balance(broken, d) > 1e-5
