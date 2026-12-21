import hashlib
import struct

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import index
from atompile.audit import OBJECTS
from atompile.fetch import atomic_json, digest
from atompile.records import SCHEMA as FRAME
from atompile.release import Package


def geometry(shift=0.0, **values):
    item = dict(
        n_atoms=2,
        atomic_numbers=[6, 1],
        positions_angstrom=[[0.0, 0.0, 0.0], [1.0 + shift, 0.0, 0.0]],
        pbc=[False, False, False],
        cell_angstrom=[[0.0] * 3] * 3,
        energy_ev=-1.0,
    )
    item.update(values)
    return item


def test_key_precision_site_order_and_boundaries():
    cases = [
        geometry(),
        geometry(-1e-9, energy_ev=-19.0, method="different"),
        geometry(positions_angstrom=[[-0.0, 0.0, 0.0], [1.0, 0.0, -0.0]]),
        geometry(0.001),
        geometry(atomic_numbers=[1, 6]),
        geometry(cell_angstrom=np.eye(3).tolist()),
        geometry(pbc=[True, False, True], cell_angstrom=np.eye(3).tolist()),
    ]
    batch = pa.RecordBatch.from_pylist(cases, schema=FRAME)
    values, groups, roles, masks = index.batch_keys(batch)
    data = (
        b"atompile/cartesian-f32-v1\0"
        + struct.pack("<IBBB", 2, 0, 6, 1)
        + struct.pack("<15f", *([0] * 12), 1, 0, 0)
    )
    hexes = index.hex_column(values).to_pylist()
    assert hexes[0] == hashlib.sha256(data).hexdigest()
    assert len(set(hexes[:3])) == 1
    assert len(set(hexes)) == 5
    assert set(groups) == {"composition/H1,C1"} and len(set(roles)) == 1
    assert masks.tolist() == [0, 0, 0, 0, 0, 0, 5]
    with pytest.raises(ValueError, match="Invalid frame"):
        index.batch_keys(pa.RecordBatch.from_pylist([geometry(n_atoms=1)], schema=FRAME))


def make_inventory(tmp_path):
    inventory = tmp_path / "inventory"
    data = tmp_path / "atoms"
    inventory.mkdir()
    rows = []
    for name, role, frames in [
        ("one", "pool", [geometry(), geometry(), geometry(0.1), geometry(0.4)]),
        ("two", "pool", [geometry(), geometry(0.3), geometry(0.2)]),
        ("reserved", "audit", [geometry(0.1), geometry(0.2), geometry(0.5)]),
    ]:
        token = hashlib.sha256(name.encode()).hexdigest()
        path = data / "frames" / name / (token[:16] + ".parquet")
        path.parent.mkdir(parents=True)
        for i, f in enumerate(frames):
            f.update(source=name, object="geom", source_row=100 + i)
        pq.write_table(pa.Table.from_pylist(frames, schema=FRAME), path)
        rows.append(
            dict(
                source=name,
                object="geom",
                role=role,
                lock_id=token,
                status="processed",
                frame_file=str(path.relative_to(data)),
                frame_sha256=digest(path),
                frames=len(frames),
            )
        )
    obj = inventory / "objects.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=OBJECTS), obj)
    atomic_json(
        inventory / "coverage.json",
        dict(inventory_sha256=digest(obj), records_sha256="fixtures", totals=dict(frames=10)),
    )
    return inventory, data


def test_duplicate_representation_and_split_barrier(tmp_path):
    inventory, data = make_inventory(tmp_path)
    dest = tmp_path / "index"
    report = index.build(inventory, data, dest, 0)
    counts = report["totals"]
    assert counts["frames"] == 10 and counts["distinct"] == 6
    assert counts["repeated"] == 3 and counts["across_sources"] == 3
    assert counts["maximum_copies"] == 3
    assert counts["within_source_extras"] == 1
    assert counts["pool_only"] == 3 and counts["shared_with_audit"] == 2
    assert counts["audit_only"] == 1
    rows = pq.read_table(dest / "pool-0000.parquet").to_pylist()
    assert [r["copies"] for r in rows] == [3, 3, 2, 1, 3, 1, 2]
    assert [r["first"] for r in rows] == [True, False, False, True, False, True, False]
    assert [r["sources"] for r in rows] == [2, 2, 2, 1, 2, 1, 2]
    assert [r["frame_row"] for r in rows] == [0, 1, 2, 3, 0, 1, 2]
    assert [r["source_row"] for r in rows] == [r["frame_row"] + 100 for r in rows]
    assert [r["in_audit"] for r in rows] == [False, False, True, False, False, False, True]
    assert rows[4]["first_within_source"] and not rows[1]["first_within_source"]
    pkg = Package(tmp_path / "snapshot")
    index.add_release(pkg, dest, inventory)
    assert pkg.totals["geometry_index"] == {"pool": 7, "audit": 3}
    with pytest.raises(FileExistsError):
        index.build(inventory, data, dest, 0)
    with pytest.raises(ValueError, match="reserve"):
        index.build(inventory, data, tmp_path / "another", 1e12)
    (dest / "pool-0000.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="format"):
        index.add_release(Package(tmp_path / "second"), dest, inventory)


def test_exact_lookup_on_composition_and_hash(tmp_path):
    from atompile.lookup import extract, reduced
    from atompile.tasks import split_for

    assert reduced("C2H6") == reduced("CH3") == "composition/H3,C1"
    for invalid in ("C0", "Xx2", "Na.Cl", "", "H-1", "H1.5"):
        with pytest.raises(ValueError):
            reduced(invalid)
    folder, root = make_inventory(tmp_path)
    dest = tmp_path / "keys"
    index.build(folder, root, dest, 0)
    snapshot = tmp_path / "snapshot"
    package = Package(snapshot)
    index.add_release(package, dest, folder)
    for row in index.inventory(folder)[1]:
        path = root / row["frame_file"]
        package.table("frames", row["role"], path, key=row["source"] + "-" + path.name)
    atomic_json(snapshot / "manifest.json", dict(files=package.files))
    split = split_for("composition/H1,C1")
    out = tmp_path / "query"
    result = extract(snapshot, out, composition="C2H2", split=split, xyz=True, required=["energy"])
    assert result["rows"] == result["distinct"] == 3
    assert pq.ParquetFile(out / "frames.parquet").schema_arrow.equals(FRAME)
    assert 'pbc="F F F"' in (out / "0000.xyz").read_text()
    assert all(not e["in_audit"] for e in result["entries"])
    known = result["entries"][0]["geometry_sha256"]
    all_rows = extract(snapshot, tmp_path / "exact", geometry=known, split=split, keep_repeats=True)
    assert all_rows["rows"] == 3
    assert (
        extract(snapshot, tmp_path / "two", source="two", geometry=known, split=split)["rows"] == 1
    )
    assert extract(snapshot, tmp_path / "reserved", split="audit")["rows"] == 3
    a, b = [
        extract(snapshot, tmp_path / k, seed=133, split=split, limit=2)["entries"]
        for k in ("a", "b")
    ]
    assert a == b and len(a) == 2
    with pytest.raises(ValueError, match="No matching"):
        extract(snapshot, tmp_path / "none", required=["charges"], split=split)
    with pytest.raises(ValueError, match="manifest"):
        extract(snapshot, tmp_path / "none", sha256="bad")
    with pytest.raises(FileExistsError):
        extract(snapshot, out)
    p = next((snapshot / "data/frames/pool").glob("one*.parquet"))
    p.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Inconsistent table"):
        extract(snapshot, tmp_path / "changed", source="one", split=split)


def test_exact_comparison_rehydrates_the_first_row_per_source(tmp_path):
    from atompile import overlap

    inv, root = make_inventory(tmp_path)
    keys, out = tmp_path / "keys", tmp_path / "matched"
    index.build(inv, root, keys, 0)
    result = overlap.build(inv, root, keys, out)
    assert result["matched_geometries"] == 3
    assert result["summary"]["total"]["pairs"] == 3
    assert result["summary"]["total"]["equal_energy"] == 3
    assert "force_pairs" not in result["summary"]["total"]
    pkg = Package(tmp_path / "release")
    overlap.add_release(pkg, out, keys)
    assert pkg.totals[overlap.NAME]["audit"] == 2
    assert sum(pkg.totals[overlap.NAME].values()) == 3
    (out / next(iter(result["files"]))).write_bytes(b"x")
    with pytest.raises((ValueError, pa.ArrowInvalid)):
        overlap.add_release(Package(tmp_path / "broken"), out, keys)


def test_comparison_filters_ambiguous_components_but_retains_all_force_errors():
    from atompile.overlap import compare

    x = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 1, 0]], dtype=float)
    y = x.copy()
    y[0, 0] = -1
    y[2, 1] = 0.2
    m = compare(x, y)
    assert not m["equal_forces"] and m["force_squared_error"] == pytest.approx(4.04)
    assert m["eligible"] == 2 and m["same_direction"] == 1
    assert m["cosine_sum"] == 0
    assert compare(None, x) == {"both_forces": False}
    with pytest.raises(ValueError):
        compare(x, x[:-1])


def test_stream_batches_filter_and_distribute_complete_objects(tmp_path):
    from atompile.stream import frame_batches
    from atompile.tasks import split_for

    folder, root = make_inventory(tmp_path)
    dest = tmp_path / "keys"
    index.build(folder, root, dest, 0)
    snapshot = tmp_path / "snapshot"
    pkg = Package(snapshot)
    index.add_release(pkg, dest, folder)
    for r in index.inventory(folder)[1]:
        p = root / r["frame_file"]
        pkg.table("frames", r["role"], p, key=r["source"] + "-" + p.name)
    atomic_json(snapshot / "manifest.json", dict(files=pkg.files))
    sha = digest(snapshot / "manifest.json")
    split = split_for("composition/H1,C1")

    def get(**kw):
        batches = list(frame_batches(snapshot, split=split, batch_size=2, sha256=sha, **kw))
        assert all(0 < len(b) <= 2 for b in batches)
        return [d for b in batches for d in b.to_pylist()]

    full = get()
    assert [r["source_row"] for r in full] == [100, 101, 103, 100, 101]
    assert not any(r["in_audit"] or r["force_origin"] for r in full)
    assert len(get(distinct="source")) == 4
    assert len(get(distinct="global", required=("energy",), composition="CH")) == 3
    assert len(get(source="two")) == 2
    assert get(required=["stress"]) == []
    parts = [get(workers=3, worker=w) for w in range(3)]
    assert (
        len({(x["source"], x["frame_row"]) for batch in parts for x in batch})
        == sum(map(len, parts))
        == 5
    )
    assert sum(map(len, frame_batches(snapshot, split="audit"))) == 3
    with pytest.raises(ValueError, match="manifest"):
        list(frame_batches(snapshot, sha256="x"))
    with pytest.raises(ValueError, match="worker"):
        get(workers=0)


def test_batched_ani_references_require_identity_and_recompute_norm(tmp_path):
    from atompile import ani_reference as ref
    from atompile import stream

    token = "a" * 64
    rows = [
        geometry(source="ani2x", source_row=j, object="obj", forces_ev_a=[[1, 2, 3], [-1, -2, -3]])
        for j in range(4)
    ]
    b = pa.RecordBatch.from_pylist(rows, schema=FRAME)
    _, loc = index.source_batch(b, dict(source="ani2x", object="obj", lock_id=token), 0)
    items = [
        dict(
            lock_id=token,
            source_row=j,
            frame_row=j,
            n_atoms=2,
            reference_row=j,
            native_indices=[0, 1],
            different=True,
            forces_ev_a=[[3.0, 4.0, 0.0], [-3.0, -4.0, 0.0]],
        )
        for j in range(4)
    ]

    def table():
        return pa.RecordBatch.from_pylist(items, schema=ref.SCHEMA)

    fixed = stream.aligned(b, table(), loc)
    assert fixed["max_force_ev_a"].to_pylist() == [5.0] * 4
    assert fixed["forces_ev_a"].equals(table()["forces_ev_a"])
    with pytest.raises(ValueError, match="independently"):
        stream.join(b, loc, None)
    items[1]["native_indices"] = [1, 1]
    with pytest.raises(ValueError, match="permutation"):
        stream.aligned(b, table(), loc)
    items[1]["source_row"] = 3
    with pytest.raises(ValueError, match="locator"):
        stream.aligned(b, table(), loc)


def test_source_atlas_preserves_audit_boundary_and_escaped_metadata(tmp_path):
    from atompile import atlas
    from atompile.tasks import split_for

    folder, root = make_inventory(tmp_path)
    keys = tmp_path / "keys"
    index.build(folder, root, keys, 0)
    snap = tmp_path / "release"
    pkg = Package(snap)
    index.add_release(pkg, keys, folder)
    catalog = []
    stats = {}
    for r in index.inventory(folder)[1]:
        p = root / r["frame_file"]
        pkg.table("frames", r["role"], p, key=r["source"] + "-" + p.name)
        catalog.append(
            dict(
                id=r["source"],
                role=r["role"],
                origin="https://example.org",
                credit="</script><b>test</b>",
                family="fixture",
            )
        )
        stats[r["source"]] = dict(frames=r["frames"], verified_bytes=1234)
    atomic_json(folder / "catalog.json", catalog)
    atomic_json(folder / "coverage.json", dict(totals=dict(frames=10), sources=stats))
    for key in ("catalog.json", "coverage.json"):
        pkg.add(folder / key, "provenance/" + key)
    atomic_json(snap / "manifest.json", dict(files=pkg.files))
    split = split_for("composition/H1,C1")
    data = atlas.sample(snap, split=split)
    assert atlas.sample(snap, split="all")["sources"] == data["sources"]
    assert data["sources"]["reserved"]["samples"] == []
    assert data["sources"]["one"]["eligible"] == 2
    assert data["sources"]["two"]["eligible"] == 2
    one = data["sources"]["one"]["samples"]
    assert [r["frame"]["source_row"] for r in one] == [100, 103]
    assert all(not r["index"]["in_audit"] for r in one)
    combined = atlas.sample(snap, split=split, include_audit=True, limit=1)
    reserved = combined["sources"]["reserved"]["samples"]
    assert len(reserved) == 1 and reserved[0]["index"]["in_audit"]
    assert combined["sources"]["one"]["samples"][0]["index"]["geometry_sha256"] == min(
        r["index"]["geometry_sha256"] for r in one
    )
    out = tmp_path / "preview.html"
    report = atlas.render(combined, out)
    assert (report["sources"], report["represented"], report["sites"]) == (3, 3, 6)
    assert "</script><b>" not in out.read_text()
    with pytest.raises(FileExistsError):
        atlas.render(combined, out)
    with pytest.raises(ValueError, match="manifest"):
        atlas.sample(snap, sha256="other")
    with pytest.raises(ValueError, match="No frames"):
        atlas.sample(snap, max_atoms=1)
    with pytest.raises(ValueError, match="independent"):
        atlas.check(dict(frame=dict(one[0]["frame"], source="ani2x")))
