"""Check that the paired training release preserves every repeat and missing observation."""

from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import mounting_labels
from nanollm.rival import league
from nanollm.workshop import repeat_archive as archive
from nanollm.workshop import shims


def roundtrip(rows, schema):
    t = pa.Table.from_pylist(rows, schema=schema)
    buffer = pa.BufferOutputStream()
    pq.write_table(t, buffer, compression="zstd")
    stored = pq.read_table(pa.BufferReader(buffer.getvalue()))
    assert stored.equals(t)
    return stored.to_pylist()


def test_all_and_only_training_receipts():
    paths = list(archive.addresses())
    assert len(set(paths)) == len(paths) == 640
    assert Counter(k for k, _, _ in paths) == mounting_labels.SIZES
    assert all(not optional and "site-0000" not in name for _, name, optional in paths)
    assert {"training.json", "choices.json"}.isdisjoint(archive.inputs())
    assert archive.inputs()["results.json"] == archive.study.REPORT
    assert not {shims.TRAIN, shims.SEAL, shims.REPORT}.intersection(archive.inputs().values())
    assert (
        sum(archive.study.plan(k)["launches"] for k in archive.study.NEW) + 2 * 6096
        == archive.COUNTS["measurements"]
    )
    assert set(archive.scripts()) >= {
        "atompile.shim_results",
        "atompile.mounting_labels",
        "nanollm.workshop.shim_archive",
    }


def test_training_repeats_missing_horizon_stays_missing():
    data = []
    for i in (4, 68):
        site = shims.sites()["train"][i]
        case = [dict(passed=[0] * 8, work=0.0)] * 6
        game = archive.games.game_row("train", i, site, case)
        target = mounting_labels.target([game, game])
        empty = dict(target, winners=[])
        data.append(
            dict(
                id=game["id"],
                short=target,
                extended=None if i == 68 else empty,
                **{k: game[k] for k in ("machines", "candidate", "prompt", "installation")},
            )
        )
    saved = roundtrip(data, archive.TARGETS)
    assert saved == data
    assert saved[0]["extended"]["winners"] == []
    assert saved[1]["extended"] is None


def test_window_types():
    row = dict(
        id="deep.0004",
        candidate=0,
        case="cold_forward",
        status="slipped",
        requested_steps=1900000,
        steps=990000,
        angles=[0.1, 0.2, 0.3, None],
        early=0.96,
        late=None,
        first_phase=980000,
        first_support=0,
        first_clearance=None,
    )
    missing = dict(
        row,
        status="unseated",
        steps=0,
        angles=None,
        early=None,
        first_phase=None,
        first_support=None,
    )
    assert roundtrip([row, missing], archive.WINDOWS) == [row, missing]


def test_receipt_names_cannot_cross_boundaries(tmp_path):
    root = tmp_path / "source"
    name = archive.study.filename(4)
    stages = [("train", name, False), ("quarter", name, False)]
    dirs = archive.locations(root / "original", root / "repeats")
    for stage, key, _ in stages:
        league.store(dirs[stage] / key, dict(example=stage))
    tab = archive.evidence.collect(dirs, stages)
    out = tmp_path / "restored"
    restored = archive.locations(out / "original", out / "repeats")
    archive.evidence.restore(tab, restored, stages)
    assert archive.evidence.collect(restored, stages).equals(tab)
    for key in ("test", "../unexpected"):
        row = tab.to_pylist()[0]
        changed = pa.Table.from_pylist([{**row, "study": key}], schema=tab.schema)
        with pytest.raises(ValueError, match="Unexpected"):
            archive.evidence.restore(
                changed, archive.locations(tmp_path / "empty1", tmp_path / "empty2"), stages
            )
