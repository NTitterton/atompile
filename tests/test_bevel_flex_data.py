"""Do not let one frozen mounting count twice as a set of independent force labels."""

import importlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.bevel import relaxed


def synthetic(peak=3, *, skipped=False):
    rng = np.random.default_rng(408)
    x = rng.normal(size=(relaxed.N, 3))
    f = rng.normal(size=x.shape)
    k = dict(case=1, stage="testing", source=1858, direction=1)
    frame = dict(key=k, alpha=0.1, beta=0.2, ps=21.0)
    recordings = []
    for mode in relaxed.SUPPORTS:
        row = dict(job=dict(mode=mode, index=1280, peak=peak), pose=k)
        arrays = dict(start=x)
        if not skipped:
            row["solver"] = dict(energy_ev=1.0, final_ev=0.5)
            arrays.update(force=f, relaxed=x + 0.1, final_force=f * 0.5)
        recordings.append((row, arrays))
    return recordings, [frame] * (peak + 1)


def test_pair_sharing_and_corruption(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = importlib.import_module("bevel_flex_package")
    first, frames = synthetic()
    states = list(module.states(first, frames))
    assert len(states) == 3 and states[0]["support"] == "rigid"
    changes = [e.copy() for e in states]
    changes[2]["positions_angstrom"] = changes[2]["positions_angstrom"] + 0.1
    with pytest.raises(ValueError, match="geometry"):
        list(relaxed.decode(pa.RecordBatch.from_pylist(changes, schema=relaxed.STATE)))
    first[1][1]["force"] = first[1][1]["force"].copy()
    first[1][1]["force"][17, 1] += 1.0e-5
    with pytest.raises(ValueError, match="starting arrays"):
        list(module.states(first, frames))
    omitted, poses = synthetic(peak=4, skipped=True)
    single = list(module.states(omitted, poses))
    assert len(single) == 1 and single[0]["forces_ev_a"] is None
    pkg = Package(tmp_path / "demo")
    edges = [
        dict(
            from_state=states[0]["state_id"],
            to_state=r["state_id"],
            support=r["support"],
            excluded="",
        )
        for r in states[1:]
    ] + [
        dict(
            from_state=single[0]["state_id"],
            to_state=None,
            support=kind,
            excluded="initial_overlap",
        )
        for kind in relaxed.SUPPORTS
    ]
    module.store(pkg, "contacts", pa.Table.from_pylist(edges))
    for n, records in enumerate([states[:2], states[2:] + single]):
        module.store(pkg, "states", pa.Table.from_pylist(records, schema=relaxed.STATE), n)
    card = tmp_path / "example.md"
    card.write_text("# Test\n\n{{COUNTS}}\n")
    pkg.finish(card, "Example", "contacts", {})
    db = Snapshot(pkg.path)
    assert len(list(relaxed.frames(db))) == 4
    rows = list(relaxed.pairs(db))
    assert len(rows) == 4 and rows[0][1] is rows[1][1]
    assert rows[2][2] is None and rows[3][1].forces is None
    assert np.array_equal(rows[0][1].positions, first[0][1]["start"])
    assert np.array_equal(rows[0][1].forces, first[0][1]["force"])
    assert np.array_equal(next(relaxed.frames(db, offset=2, take=1)).forces, rows[1][2].forces)


def test_full_snapshot(monkeypatch):
    path = Path("artifacts/experiments/bevel-flex")
    if not path.exists():
        pytest.skip("Requires the full matched force snapshot")
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = importlib.import_module("bevel_flex_package")
    doc = json.loads(module.RECEIPT.read_bytes())
    db = Snapshot(path, sha256=doc["sha256"])
    assert db.counts == doc["counts"]
    edge, start, end = next(relaxed.pairs(db))
    assert start.positions.shape == (10092, 3)
    assert start.info["state_id"] == edge["from_state"]
    assert (end is None) == (edge["to_state"] is None)


def test_provenance_keeps_both_plan_and_outcomes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = importlib.import_module("bevel_flex_package")
    entries = {module.provenance(p): p for p in module.SOURCES}
    assert len(entries) == len(module.SOURCES)
    assert entries["provenance/bevel-flex-plan.json"] == Path("configs/bevel-flex.json")
    assert entries["provenance/bevel-flex.json"] == Path("reports/bevel-flex.json")
