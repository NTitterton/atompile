import json
import runpy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import v1, workspace
from atompile.fetch import atomic_json, digest
from atompile.release import Package

verify_files = runpy.run_path("scripts/check_release.py")["verify_files"]


def sample(root):
    target = root / "sample"
    table = root / "positions.parquet"
    package = Package(target)
    for split, n in (("train", 3), ("validation", 1)):
        pq.write_table(pa.table({"index": list(range(n))}), table)
        package.table("sites", split, table)
    package.write(
        dict(
            verification="fixture",
            totals=dict(source_bytes=20, verified_bytes=10),
            verified_sources=1,
        ),
        Path("cards/atompile.md"),
    )
    return target


def test_reader_checks_every_shard_and_pinned_digest(tmp_path):
    target = sample(tmp_path)
    manifest = target / "manifest.json"
    sha = digest(manifest)
    receipt = verify_files(target, sha)
    assert receipt["counts"] == {"sites": {"train": 3, "validation": 1}}
    receipt["counts"]["sites"]["train"] += 1
    atomic_json(manifest, receipt)
    with pytest.raises(ValueError, match="manifest digest"):
        verify_files(target, sha)
    with pytest.raises(ValueError, match="row totals"):
        verify_files(target)
    entry = receipt["files"]["data/sites/train/positions.parquet"]
    entry["rows"] += 1
    atomic_json(manifest, receipt)
    with pytest.raises(ValueError, match="number of rows"):
        verify_files(target)
    entry["split"] = "validation"
    atomic_json(manifest, receipt)
    with pytest.raises(ValueError, match="Misplaced"):
        verify_files(target)


def test_reader_does_not_pick_up_unlisted_parquet(tmp_path):
    target = sample(tmp_path)
    stray = target / "data/sites/train/untracked.parquet"
    pq.write_table(pa.table(dict(index=[12])), stray)
    with pytest.raises(ValueError, match="Unlisted"):
        verify_files(target)


def test_complete_build_requires_audit_and_all_machine_tables(tmp_path):
    spec = dict(selection_sha256="abc")
    info = dict(
        verification="raw and normalized rehashed",
        totals=dict(frames=8),
        verified_sources=4,
        complete_sources=3,
        sources={},
        build="frames-v1",
    )
    atomic_json(tmp_path / "provenance/coverage.json", info)
    atomic_json(tmp_path / "provenance/selection.json", spec)
    complete = workspace.mapping(workspace.AVAILABLE, workspace.SPLITS, fields=True)
    complete.update({f"provenance/mobile-{s}.json": {} for s in v1.MOBILE})
    complete.update({f"data/{s.replace('-', '_')}/audit/{s}.parquet": {} for s in v1.CONTROLS})
    manifest = dict(
        files=complete,
        counts=dict(
            frames=dict(audit=1, pool=7), tasks_aligned=dict(train=3, validation=2, test=1)
        ),
    )
    v1.require_full(tmp_path, manifest, spec, info)
    with pytest.raises(ValueError, match="selection"):
        v1.require_full(tmp_path, manifest, dict(selection_sha256="d"), info)
    with pytest.raises(ValueError, match="audit differs"):
        v1.require_full(tmp_path, manifest, spec, dict(info, complete_sources=2))
    complete.pop("data/gear_loads/test/S16-S32-k1.parquet")
    with pytest.raises(ValueError, match="Missing v1 simulator"):
        v1.require_full(tmp_path, manifest, spec, info)
    assert set(v1.inputs()["mobile"]) == {
        p.parent for p in v1.required() if p.parent.name.startswith("mobile")
    }


def test_refuses_existing_snapshot_even_if_inputs_absent(tmp_path):
    dest = tmp_path / "previous"
    atomic_json(dest / "manifest.json", dict(keep=True))
    with pytest.raises(FileExistsError):
        v1.build(dest)
    assert json.loads((dest / "manifest.json").read_bytes())["keep"]


@pytest.mark.parametrize(
    ("config", "split", "row_split"),
    [
        ("drive_revisions", "play", "train"),
        ("assembly_prompts", "play", "play"),
        ("force_local", "play", "train"),
        ("contacts_local", "diagnostic", "test"),
        ("drive_revisions", "test", "test"),
    ],
)
def test_audit_checks_every_internal_row_split(tmp_path, config, split, row_split):
    for name, tail in (("valid", row_split), ("mixed", "validation"), ("null", None)):
        path = tmp_path / "rows.parquet"
        pq.write_table(pa.table({"split": [row_split, tail]}), path, row_group_size=1)
        target = tmp_path / name
        package = Package(target)
        package.table(config, split, path)
        package.write(
            dict(
                verification="fixture",
                totals=dict(source_bytes=20, verified_bytes=10),
                verified_sources=1,
            ),
            Path("cards/atompile.md"),
        )
        if name == "valid":
            assert verify_files(target)["counts"][config][split] == 2
        else:
            with pytest.raises(ValueError, match="Incorrect row split"):
                verify_files(target)


def test_finish_first_fragment_on_macos(monkeypatch):
    reader = runpy.run_path("scripts/check_release.py")["read_example"]
    monkeypatch.setattr(reader.__globals__["sys"], "platform", "darwin")
    trace = []

    class View:
        num_shards = 7

        def shard(self, num_shards, index):
            assert (num_shards, index) == (7, 0)
            return self

        def with_format(self, kind):
            assert kind == "arrow"
            return self

        def iter(self, batch_size):
            assert 0 < batch_size <= 1024
            try:
                yield pa.table({"i": [12, 13]})
                yield pa.table({"i": [17, 18]})
                trace.append("finished")
            finally:
                trace.append("closed")

    assert reader(View()) == {"i": 12}
    assert trace == ["finished", "closed"]
