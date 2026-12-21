"""Sharing a prescribed input path is distinct from taking another independent sample."""

import json
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.bevel import data, study


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import check_bevel

    return check_bevel


def pilots(audit):
    cfg = study.settings()
    return audit.play.records("diagnostic", cfg)[0]


def test_grouping_distinguishes_prescribed_input_from_torque(audit):
    a = pilots(audit)[-1]
    b = deepcopy(a)
    b["design"]["input_tube"] += 0.125
    assert data.path_id(a) == data.path_id(b)
    b["design"]["output_tube"] += 0.125
    assert data.path_id(a) != data.path_id(b)
    cfg = study.settings()
    jobs = list(study.jobs(cfg, "training"))
    path_ids = []
    for job in jobs:
        r = dict(trial=asdict(job.trial), design=asdict(job.program(cfg)))
        path_ids.append(data.path_id(r))
    assert len(path_ids) == 972
    assert Counter(Counter(path_ids).values()) == {1: 828, 2: 72}
    same = dict(a, index=a["index"] + 32, case=a["case"] + 1)
    counts, n = audit.physical_groups([a, same])
    assert len(counts) == n == 1
    with pytest.raises(ValueError, match="same installed gear"):
        audit.physical_groups([a, dict(same, ratio=a["ratio"] + 0.001)])
    row = json.loads(Path("reports/bounded-bevel-examples.json").read_bytes())["rows"][0]
    changed = deepcopy(row)
    changed["design"]["input_tube"] += 0.125
    assert data.path_id(row) != data.path_id(changed)
    changed = deepcopy(row)
    changed["motor"]["inertia"] = 8
    assert data.path_id(row) != data.path_id(changed)


def test_restore_motions_and_detect_changes(audit):
    rows = pilots(audit)
    sheet = data.encode(rows, "diagnostic")
    log = json.loads(Path("reports/bevel-diagnostic.json").read_bytes())

    def checked(t):
        return audit.check_bearings(study.settings(), "diagnostic", t, log, None)

    assert checked(sheet) == rows
    for key, value in [("path_id", "f" * 64), ("passed", True), ("peak_input_pn_nm", 0.125)]:
        damaged = sheet.to_pylist()
        damaged[0][key] = value
        with pytest.raises(ValueError):
            checked(pa.Table.from_pylist(damaged, schema=sheet.schema))
    with pytest.raises(ValueError):
        checked(sheet.slice(1))
    with pytest.raises(ValueError, match="unrepresented"):
        data.encode([dict(rows[0], dropped_field=123)], "diagnostic")


def test_portable_geometry_and_energy(tmp_path, audit):
    cfg, base = audit.bounded.settings()
    book = json.loads(Path("reports/bounded-bevel-examples.json").read_bytes())
    pkg = audit.package.Package(tmp_path / "dataset", link_large=False)
    audit.package.reference(pkg, base)
    audit.package.add(pkg, "bearings", "diagnostic", data.encode(pilots(audit), "diagnostic"))
    sheet = data.encode(book["rows"], "examples", gear=cfg["gear"])
    audit.package.add(pkg, "motors", "examples", sheet)
    card = tmp_path / "card.md"
    card.write_text("Testing\n\n{{COUNTS}}")
    pkg.finish(card, "Bevel sample", "motors", {})
    db = Snapshot(pkg.path, sha256=digest(pkg.path / "manifest.json"))
    drawing = data.Drawing(db)
    assert np.array_equal(drawing.numbers, study.g.assembly().numbers)
    assert len(audit.table(db, "sites")) == 10092
    assert len(audit.table(db, "bonds")) == 14810
    assert len(audit.table(db, "designs")) == 2592
    assert len(audit.table(db, "supports")) == 8192
    assert data.decode(audit.table(db, "bearings", "diagnostic"), "diagnostic") == pilots(audit)
    table = audit.table(db, "motors", "examples")
    assert table.equals(sheet)
    restored = data.decode(table, "examples", gear=cfg["gear"])
    jobs = [j for j in audit.bounded.agenda(cfg, base) if j.stage == "examples"]
    for job, row in zip(jobs, restored, strict=True):
        data.restore(row, trial=job.trial, design=job.design, motor=job.setting)
        audit.bounded.check(cfg, base, job, row)
        audit.check_pose(drawing, row)
    assert audit.fingerprint(restored) == book["sha256"]
    alternatives = [dict(row, index=1280 + i) for i, row in enumerate(restored)]
    portable = data.encode(alternatives, "examples", transfer=True)
    assert data.decode(portable, "examples", transfer=True) == alternatives
    with pytest.raises(ValueError):
        data.encode(restored, "examples", transfer=True)
    with pytest.raises(ValueError):
        data.decode(portable, "examples", gear=1280)
    moved = deepcopy(restored[0])
    moved["design"].update(phase=-0.04, input_tube=0.375, output_tube=-1 / 24)
    moved["design"]["mount"]["lateral"] = 0.1
    moved["trial"]["start"] = 0.6
    audit.check_pose(drawing, moved)
    with pytest.raises(ValueError):
        data.decode(table, "examples", gear=cfg["gear"] + 1)


def test_complete_snapshot(audit):
    path = Path("artifacts/experiments/bevel")
    receipt = Path("reports/bevel-audit.json")
    if not (path.is_dir() and receipt.is_file()):
        pytest.skip("Requires the complete bearing and motor tables")
    log = json.loads(receipt.read_bytes())
    # Avoid the independent training repeat in the ordinary test suite.
    db = Snapshot(path, sha256=log["sha256"])
    assert db.counts["bearings"]["train"] == 31104 and sum(db.counts["motors"].values()) == 506
    assert sum(db.counts["transfer"].values()) == 512
    sheet = audit.table(db, "bearings")
    assert len(set(sheet["path_id"].to_pylist())) == 900
    assert pq.ParquetFile(path / "data/supports/train/shafts.parquet").metadata.num_rows == 8192
