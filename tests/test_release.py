import hashlib

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.audit import audit_data
from atompile.catalog import Catalog, Shard, Source
from atompile.fetch import Budget, fetch
from atompile.pipeline import materialize
from atompile.release import Package, card_sections, stage


def test_audit_requires_original_and_matching_output(tmp_path):
    data = pa.table(
        dict(
            configuration_id=["one"],
            method=["DFT"],
            atomic_numbers=[[1, 6]],
            positions=[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
            pbc=[[False] * 3],
            cell=[[[0.0, 0.0, 0.0]] * 3],
            nsites=[2],
            energy=[-10.0],
        )
    )
    payload = pa.BufferOutputStream()
    pq.write_table(data, payload)
    body = payload.getvalue().to_pybytes()
    source = Source(
        "sample", "carbon", "colabfit", "cc-by-4.0", "https://example.org", "trial", "Credit"
    )
    item = Shard(
        source,
        "sample.parquet",
        len(body),
        "sha256:" + hashlib.sha256(body).hexdigest(),
        "https://huggingface.co/example",
    )
    catalog = tmp_path / "lock"
    raw, dest, work, labels = [tmp_path / p for p in ("raw", "data", "work", "labels")]
    Catalog([item]).write(catalog)
    incomplete = audit_data(labels, raw, dest, work, catalog=catalog)
    assert incomplete["verified_sources"] == 0
    with pytest.raises(ValueError, match="Missing required"):
        audit_data(labels, raw, dest, work, catalog=catalog, require_all=True)
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))
    ) as c:
        fetch(c, item, raw, Budget(len(body), 0))
    with pytest.raises(ValueError, match="Missing normalized"):
        audit_data(labels, raw, dest, work, catalog=catalog, require_views=True)
    record = materialize(item, raw, dest, work)
    verified = audit_data(
        labels, raw, dest, work, catalog=catalog, require_all=True, require_views=True, rehash=True
    )
    assert verified["totals"]["frames"] == verified["verified_sources"] == 1
    assert verified["totals"]["atoms"] == 2
    packaged = tmp_path / "snapshot"
    with pytest.raises(ValueError, match="source lock"):
        stage(packaged, dest, labels)
    stage(packaged, dest, labels, catalog=catalog)
    doc = (packaged / "README.md").read_text()
    assert "1 source (`sample`)" in doc and 'name="frames", split="pool"' in doc
    assert "<!-- include:" not in doc
    assert "atompile exam" not in doc
    assert "provenance/catalog.json" in doc
    assert "provenance/drift" not in doc and "reducer_motion" not in doc
    with pytest.raises(FileExistsError):
        stage(packaged, dest, labels)
    (dest / record["output"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Invalid file"):
        audit_data(labels, raw, dest, work, catalog=catalog)
    with pytest.raises(ValueError):
        stage(tmp_path / "bad", dest, labels, catalog=catalog)
    assert not (tmp_path / "bad").exists()
    item.local(raw).write_bytes(b"X" * len(body))
    with pytest.raises(ValueError, match="Digest mismatch"):
        audit_data(labels, raw, dest, work, catalog=catalog, rehash=True)


def test_package_paths_and_metadata_immutable(tmp_path):
    pkg = Package(tmp_path / "copy")
    data = tmp_path / "input.json"
    data.write_text("initial")
    with pytest.raises(ValueError):
        pkg.add(data, "../ignored.txt")
    pkg.add(data, "sources/index.json")
    data.write_text("other")
    assert (tmp_path / "copy/sources/index.json").read_text() == "initial"
    with pytest.raises(ValueError):
        pkg.add(data, "sources/index.json")


def test_brief_roles_and_group_overlap(tmp_path):
    from atompile.curriculum import write
    from atompile.fetch import atomic_json, digest
    from atompile.release import add_briefs
    from atompile.tasks import Example

    trial = tmp_path / "trial"

    def make(role, group, prompt):
        split = "train" if role == "play" else role
        case = Example(split, group, "gear", "moore", "P6-P6", (), prompt, ("001", "002"), "001")
        f = trial / "gear" / (role + ".parquet")
        write([case], f)
        atomic_json(
            f.with_suffix(".json"),
            dict(task="gear", role=role, split=split, count=1, groups={group: 1}, sha256=digest(f)),
        )

    make("train", "mesh/P6-P6", "Design A")
    make("play", "mesh/P6-P6", "Design B")
    pkg = Package(tmp_path / "good")
    add_briefs(pkg, trial)
    assert pkg.totals["design"] == {"train": 1, "play": 1}
    make("play", "mesh/P6-P6", "Design A")
    with pytest.raises(ValueError, match="Overlapping"):
        add_briefs(Package(tmp_path / "repeated"), trial)
    make("play", "mesh/P6-P6", "Design B")
    make("test", "mesh/P6-P6", "Design C")
    with pytest.raises(ValueError, match="Overlapping"):
        add_briefs(Package(tmp_path / "mixed"), trial)


def test_build_selection_replays_only_confirmed_nonprefix_inputs(tmp_path):
    from atompile import cli, selection
    from atompile.fetch import atomic_json

    src = Source(
        "sample", "carbon", "colabfit", "cc-by-4.0", "https://example.org", "trial", "Credit"
    )
    shards = [
        Shard(
            src, f"{n}.parquet", n, "sha256:" + str(n) * 64, f"https://huggingface.co/example/{n}"
        )
        for n in range(1, 6)
    ]
    cat = Catalog(shards)
    cat.write(tmp_path / "cat")
    path = tmp_path / "sample.json"
    for indices in ([1, 3], [0, 1, 3, 4]):
        subset = [shards[i] for i in indices]
        spec = selection.manifest(cat, [s.token for s in subset])
        atomic_json(path, spec)
        assert selection.read(cat, path).shards == subset
        atomic_json(path, dict(spec, keys=spec["keys"] + ["missing"]))
        with pytest.raises(ValueError, match="source lock"):
            selection.read(cat, path)
    calls = []
    atomic_json(path, selection.manifest(cat, [shards[1].token, shards[4].token]))
    args = cli.parser().parse_args(
        [
            "--sources",
            str(tmp_path / "cat"),
            "fetch",
            "--selection",
            str(path),
            "--first",
            "1",
            "--max-gb",
            "0.01",
        ]
    )
    from unittest.mock import patch

    with patch.object(cli, "fetch_all", side_effect=lambda chosen, *a, **kw: calls.extend(chosen)):
        cli.run(args)
    assert [s.key for s in calls] == [shards[1].key]


def test_v1_object_totals_match_verified_receipts():
    import json
    from pathlib import Path

    from atompile import selection

    inventory = json.loads(Path("reports/atompile.json").read_bytes())
    cat = selection.read(Catalog.load(), Path("sources/v1.json"))
    assert len(cat.shards) == inventory["totals"]["full_objects"]
    for name, row in inventory["sources"].items():
        selected = [s for s in cat.shards if s.source.id == name]
        assert len(selected) == row["full_objects"]
        assert sum(s.size for s in selected) == row["verified_bytes"]


def test_snapshot_card_requires_real_tables_and_splits():
    card = (
        "before\n<!-- include: forces/pool -->\nreading\n"
        "<!-- include: frames forces provenance/units.json -->\nconversion\n"
        "<!-- include: * -->\ncredit\n"
    )
    rows = {"frames": {"pool": 2}, "forces": {"audit": 2}}
    assert card_sections(card, rows, {}) == "before\ncredit\n"
    rows["forces"]["pool"] = 1
    assert card_sections(card, rows, {}) == "before\nreading\ncredit\n"
    with pytest.raises(ValueError, match="provenance/units"):
        card_sections(card, rows, {}, complete=True)
    full = card_sections(card, rows, {"provenance/units.json": {}}, complete=True)
    assert full == "before\nreading\nconversion\ncredit\n"
    with pytest.raises(ValueError, match="Invalid card condition"):
        card_sections("<!-- include: -->", rows, {})
