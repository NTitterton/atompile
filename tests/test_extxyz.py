"""Balanced sampling, exact cell/label recovery and source-specific attribution."""

import io
import json
import runpy

import numpy as np
import pyarrow as pa
import pytest
from test_geometry_index import geometry, make_inventory

from atompile import ani, cli, extxyz, index, lookup
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.tasks import split_for


def stream():
    rows = []
    for i in range(5):
        for name in ["one", "two"]:
            rows.append(dict(source=name, geometry_sha256=str(i % 4), lock_id=name, frame_row=i))
    return pa.Table.from_pylist(rows)


@pytest.mark.parametrize("seed", [None, 0, 44])
@pytest.mark.parametrize("repeat", [True, False])
def test_balanced_selection_matches_independent_queries(seed, repeat):
    table = stream()
    a = lookup.choose(table.to_batches(max_chunksize=3), 4, repeat, seed, per_source=True)
    b = lookup.choose(table.to_batches(), 4, repeat, seed, per_source=True)
    assert a == b
    for key in ["one", "two"]:
        single = pa.Table.from_pylist([r for r in table.to_pylist() if r["source"] == key])
        assert [r for r in a if r["source"] == key] == lookup.choose(
            single.to_batches(), 4, repeat, seed
        )
        assert sum(r["source"] == key for r in a) == 4
    assert len(lookup.choose(table.to_batches(), 10, repeat, seed, per_source=True)) == (
        10 if repeat else 8
    )


def parent(tmp):
    folder, root = make_inventory(tmp)
    dest = tmp / "keys"
    index.build(folder, root, dest, 0)
    snapshot = tmp / "snapshot"
    package = Package(snapshot)
    index.add_release(package, dest, folder)
    sources = []
    for row in index.inventory(folder)[1]:
        path = root / row["frame_file"]
        package.table("frames", row["role"], path, key=row["source"] + "-" + path.name)
        sources.append(
            dict(
                id=row["source"],
                family="test",
                reader="test",
                role=row["role"],
                credit=row["source"] + " authors",
                origin="https://example.com",
                license="cc-by-4.0",
                version="v1",
            )
        )
    atomic_json(tmp / "sources.json", sources)
    package.add(tmp / "sources.json", extxyz.CATALOG)
    atomic_json(snapshot / "manifest.json", dict(files=package.files))
    return snapshot


def test_outputs_and_rejections(tmp_path):
    root = parent(tmp_path)
    dest = tmp_path / "q"
    params = dict(split=split_for("composition/H1,C1"), per_source=1, extxyz=True)
    d = lookup.extract(root, dest, **params)
    assert (d["rows"], d["distinct"]) == (2, 1)
    assert not d["suspect_force_rows"] and [x["id"] for x in d["credits"]] == ["one", "two"]
    assert d["query"]["per_source"] == 1 and d["query"]["limit"] is None
    assert all(digest(dest / k) == v for k, v in d["files"].items())
    assert d == json.loads((dest / "selection.json").read_bytes())
    note = (dest / "CREDITS.txt").read_text()
    assert "one authors" in note and "two authors" in note and "reserved authors" not in note
    assert (dest / "frames.extxyz").read_text().count(" energy=-1.0") == 2
    other = tmp_path / "invalid"
    for extra in (
        dict(limit=5),
        dict(allow_suspect=True),
        dict(per_source=0),
        dict(per_source=False),
    ):
        with pytest.raises(ValueError):
            lookup.extract(root, other, **(params | extra))
        assert not other.exists()
    (root / extxyz.CATALOG).write_text("[]")
    with pytest.raises(ValueError, match="Unverified"):
        lookup.extract(root, other, **params)
    assert not other.exists()
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["extract", "root", "dest", "--limit", "8", "--per-source", "1"])


def atoms():
    sample = geometry(
        0.2,
        source="ani2x",
        source_row=811,
        method='ωB97M-V/def2-TZVPD, Q=+0 e, spin field 1 "raw"',
        cell_angstrom=[[5, 1, 2], [0, 4, 1], [0, 0, 3]],
        pbc=[True, False, True],
        energy_ev=-1.234567890123456,
        forces_ev_a=[[0.1, 0.3, -9e-13], [0, 0, 1e-8]],
    )
    entry = dict(
        source="ani2x",
        source_row=811,
        n_atoms=2,
        geometry_sha256="ca" * 32,
        lock_id="bf" * 32,
        has_energy=True,
        has_forces=True,
    )
    return entry, sample


def test_correction_credits_are_required(tmp_path):
    entry, row = atoms()
    for change in (
        dict(forces_ev_a=[]),
        dict(energy_ev=np.nan),
        dict(forces_ev_a=[[1, 2, 3]]),
        dict(atomic_numbers=[0, 2]),
        dict(source_row=812),
        dict(pbc=[]),
    ):
        with pytest.raises(ValueError):
            extxyz.write_frame(io.StringIO(), 0, entry, row | change, "train", True)
    with pytest.raises(ValueError, match="Unaligned"):
        extxyz.write_frame(io.StringIO(), 0, entry, row, "train", False)
    path = tmp_path / "provenance/catalog.json"
    source = dict(
        id="ani2x",
        version="v",
        family="molecules",
        reader="test",
        license="cc-by-4.0",
        credit="our fixture",
        origin="https://example.com",
    )
    atomic_json(path, [source])
    files = {extxyz.CATALOG: dict(sha256=digest(path), bytes=path.stat().st_size)}
    for mismatch in ({}, {0: dict(doi="other")}, {1: dict(doi=ani.PAPER.version)}):
        with pytest.raises(ValueError, match="ANI"):
            extxyz.credits(tmp_path, files, [entry], mismatch)
    items = extxyz.credits(tmp_path, files, [entry], {0: dict(doi=ani.PAPER.version)})
    assert [r["id"] for r in items] == ["ani2x", ani.PAPER.id]


def test_exact_ase_read_with_skew_cell_and_missing_labels(tmp_path):
    pytest.importorskip("ase")
    from ase.io import read

    entry, row = atoms()
    path = tmp_path / "frames.extxyz"
    with path.open("w") as output:
        extxyz.write_frame(output, 0, entry, row, "test", True)
        extxyz.write_frame(
            output,
            1,
            dict(entry, source="other", has_energy=False, has_forces=False),
            dict(row, source="other", energy_ev=None, forces_ev_a=None),
            "test",
            False,
        )
    a, missing = read(path, index=":")
    np.testing.assert_array_equal(a.numbers, row["atomic_numbers"])
    np.testing.assert_array_equal(a.cell.array, row["cell_angstrom"])
    np.testing.assert_array_equal(a.get_positions(), row["positions_angstrom"])
    np.testing.assert_array_equal(a.get_forces(), row["forces_ev_a"])
    np.testing.assert_array_equal(a.pbc, row["pbc"])
    assert a.get_potential_energy() == row["energy_ev"]
    assert a.info["method"] == row["method"]
    assert a.info["force_origin"] == "ani_reference" and missing.calc is None
    assert missing.info["source"] == "other" and "force_origin" not in missing.info
    folder = parent(tmp_path)
    dest = tmp_path / "small"
    lookup.extract(folder, dest, split=split_for("composition/H1,C1"), extxyz=True, per_source=1)
    verify = runpy.run_path("scripts/check_extxyz.py")["check"]
    checked = verify(dest)
    assert checked["totals"]["energies"] == 2 and checked["totals"]["vectors"] == 0
    (dest / "frames.extxyz").write_text("corrupt")
    with pytest.raises(ValueError, match="Changed"):
        verify(dest)


def test_overlap_check_treats_audit_as_independent_trajectories():
    pytest.importorskip("ase")
    check = runpy.run_path("scripts/check_extxyz.py")["boundaries"]
    train = ({"a"}, {"composition/C1"})
    test = ({"b"}, {"composition/C1"})
    assert check({"train": train, "audit": test})["audit/train"] == {
        "geometries": 0,
        "compositions": 1,
    }
    with pytest.raises(ValueError, match="Unexpected overlap"):
        check({"train": train, "test": test})
    with pytest.raises(ValueError, match="Unexpected overlap"):
        check({"train": train, "audit": train})
