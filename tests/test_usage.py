import csv

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import direction, evidence, tasks, usage
from atompile.fetch import atomic_json, digest
from atompile.release import Package


def item(question, source, row, geometry, role="train", stage="trial", group="one"):
    return usage.Example(
        stage,
        role,
        source,
        "force",
        group,
        question,
        ((geometry.encode(), 7, (source, "file", row)),),
    )


def test_geometry_overlap_is_counted_even_across_collections():
    data = [
        item("a", "one", 0, "xyz"),
        item("b", "two", 2, "xyz", "play", "force"),
        item("c", "one", 0, "xyz", stage="continuation"),
    ]
    summary = usage.summarize(data)
    assert summary["fitting"]["source_rows"] == 2
    assert summary["fitting"]["distinct_geometries"] == 1
    assert summary["fitting"]["sites_in_distinct_geometries"] == 7
    assert summary["supervision_and_play"]["geometries"] == 1
    assert summary["supervision_and_play"]["source_rows"] == 0
    assert summary["sources"]["one"]["fit_questions"] == 2
    aliases = summary["coordinate_aliases"]
    assert len(aliases) == 1
    assert {entry["question"] for entry in aliases[b"xyz".hex()]} == set("abc")


def test_fitting_cannot_share_a_held_out_composition():
    a = item("a", "one", 0, "xyz")
    b = item("b", "one", 1, "abc", "validation")
    with pytest.raises(ValueError, match="held-out"):
        usage.summarize([a, b])
    with pytest.raises(ValueError, match="repeated"):
        usage.summarize([a, a])
    with pytest.raises(ValueError, match="Inconsistent measurements"):
        usage.summarize([a, item("c", "one", 0, "abc")])
    with pytest.raises(ValueError, match="reused"):
        usage.summarize([a, item("f", "one", 0, "xyz", stage="force")])


def test_joins_address_order_and_internal_partition():
    q = dict(
        source="a", object="b", source_rows=[0, 1], split="train", group="g", task="energy", id="x"
    )
    f = [("g", "train", (b"key", 3, ("a", "b", i))) for i in (0, 1)]
    assert len(usage.example(q, "trial", "train", f).structures) == 2
    for frames in (f[:1], f[::-1], []):
        with pytest.raises(ValueError, match="address"):
            usage.example(q, "trial", "train", frames)
    with pytest.raises(ValueError, match="address"):
        usage.example(q, "trial", "test", f)


def test_full_ledger_from_small_parquet_snapshot(tmp_path):
    pkg = Package(tmp_path / "release")

    def file(name, value):
        path = tmp_path / name
        atomic_json(path, value)
        pkg.add(path, "provenance/" + name)

    def table(cfg, part, values, schema):
        path = tmp_path / (part + ".parquet")
        pq.write_table(pa.Table.from_pylist(values, schema=schema), path)
        pkg.table(cfg, part, path)

    file(
        "catalog.json",
        [
            dict(
                id="carbon",
                family="test",
                role="pool",
                version="v",
                origin="x",
                credit='X, "Y"',
                license="cc0-1.0",
            )
        ],
    )
    stats = dict(frames=7, verified_bytes=999)
    file("coverage.json", dict(totals=stats, sources=dict(carbon=stats)))
    cursor = 0
    for role in usage.ROLES:
        part = "train" if role == "play" else role
        z = next(i for i in range(1, 119) if tasks.split_for(tasks.composition([i])) == part)
        group = tasks.composition([z])
        for stage in ["force"] if role == "play" else ["continuation", "force"]:
            cursor += 1
            k = str(cursor)
            frame = dict(
                source="carbon",
                object="piece",
                source_row=cursor,
                n_atoms=1,
                atomic_numbers=[z],
                positions_angstrom=[[0, 0, cursor]],
                cell_angstrom=[[0] * 3] * 3,
                pbc=[False] * 3,
            )
            q = dict(
                id=k,
                source="carbon",
                object="piece",
                source_rows=[cursor],
                split=part,
                task="force",
                group=group,
            )
            if stage == "force":
                table("force_local", role, [q], tasks.SCHEMA)
                table("force_frames", role, [dict(id=k, frame=frame)], direction.SCHEMA)
            else:
                table("tasks_aligned", part, [q], tasks.SCHEMA)
                table(
                    "science_examples",
                    part,
                    [dict(**q, frames=[frame], stage=stage)],
                    evidence.SCHEMA,
                )
    usage.add_release(pkg)
    manifest = pkg.path / "manifest.json"
    atomic_json(manifest, dict(files=pkg.files))
    result = usage.verify(pkg.path, digest(manifest))
    assert result["fitting"]["source_rows"] == 3
    assert result["roles"]["test"]["questions"] == 2
    assert result["aligned"] == dict.fromkeys(usage.SPLITS, 1)
    path = pkg.path / "provenance/science-sources.csv"
    with path.open(encoding="utf8", newline="") as reader:
        (row,) = csv.DictReader(reader)
    assert row["fit_rows"] == "3" and row["credit"] == 'X, "Y"'
    with pytest.raises(ValueError, match="manifest"):
        usage.verify(pkg.path, "x")
    path.write_text("changed")
    with pytest.raises(ValueError, match="Unverified"):
        usage.verify(pkg.path)
