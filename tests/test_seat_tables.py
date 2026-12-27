"""Recover a measured static transmission from the two standalone Parquet tables."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.rival import loading as stage
from nanollm.rival import seat_tables as data


def test_unseated():
    args = stage.opening()
    blocked = dict(
        status="unseated", reason="Unresolved initial load", failed=["unseated"], accepted=False
    )
    row, item = data.encode(2, ["control"], args, dict(receipt=dict(result=blocked)), None, {})
    a, b = (
        pa.Table.from_pylist([q], schema=fmt).to_pylist()[0]
        for q, fmt in ((row, data.TRIAL), (item, data.ATOMS))
    )
    restored = data.Measurement.read(a, b)
    assert restored.split == 0 and restored.core is None
    assert restored.trial["energy_after_ev"] is None
    with pytest.raises(ValueError, match="availability"):
        data.Measurement.read(dict(a, status="measured"), b)
    with pytest.raises(ValueError, match="Mismatched"):
        data.Measurement.read(a, dict(b, id=4))


def test_roundtrip(tmp_path):
    if not (stage.DATA / "pilot" / "atoms.npz").exists() or not stage.seat.parts.LIBRARY.is_file():
        pytest.skip("Requires loaded pilot")
    record = json.loads(Path("reports/static-load-pilot.json").read_bytes())
    with np.load(stage.DATA / "pilot" / "atoms.npz", allow_pickle=False) as fp:
        fields = dict(fp)
    args = stage.opening()
    f = stage.audit(args, record["receipt"], fields)
    row, item = data.encode(0, ["pilot"], args, record, f, fields)
    out = Package(tmp_path / "db")
    for name, v, schema in (("trials", row, data.TRIAL), ("atoms", item, data.ATOMS)):
        path = tmp_path / (name + ".parquet")
        pq.write_table(pa.Table.from_pylist([v], schema=schema), path, compression="zstd")
        out.table(name, "diagnostic", path)
    card = tmp_path / "card.md"
    card.write_text("# Example\n{{COUNTS}}\n")
    out.finish(card, "Diagnostic", "trials", {})
    (trial,) = data.measurements(Snapshot(out.path), "diagnostic")
    assert trial.verify(["pilot"], args, record["key"]) == record
    assert np.array_equal(trial.arrays["loaded"], fields["loaded"])
    assert np.array_equal(trial.core, f.fixed)
    with pytest.raises(ValueError, match="Different task"):
        trial.verify(["pilot"], args, "other")
    with pytest.raises(ValueError, match="Changed positions"):
        data.Measurement.read(row, dict(item, loaded=item["start"]))
    changed = trial.bonds.copy()
    changed[0] = [0, trial.split]
    with pytest.raises(ValueError, match="indexing"):
        data.Measurement.read(row, dict(item, bonds=changed))
    trial.numbers[0] = 0
    with pytest.raises(ValueError, match="structure"):
        trial.verify(["pilot"], args, record["key"])


@pytest.mark.parametrize("with_repairs", [False, True])
def test_pilot_package(tmp_path, monkeypatch, with_repairs):
    """Read both pilot-only archives and archives with an extra repair cohort."""
    if not (stage.DATA / "pilot" / "atoms.npz").exists() or not stage.seat.parts.LIBRARY.is_file():
        pytest.skip("Needs the loaded pilot and native contacts")
    monkeypatch.syspath_prepend(str(Path("scripts/rival").resolve()))
    import seat_package as pkg

    from atompile.fetch import atomic_json, digest

    target = tmp_path / "test-load"
    plan = dict(
        study=dict(
            indices={"fixture": {"chosen": 0, "intact": 0}},
            jobs=[{"candidate": 0, "labels": ["002/league", "002/opening"]}],
        )
    )
    obs = stage.opening()
    raw = json.loads(pkg.seat.PILOT.read_bytes())
    sample = dict(raw, key=stage.fingerprint(plan))
    loader = stage.DATA / "pilot"
    root = tmp_path / "records"
    for slot, item in (("pilot", raw), ("trial-0000", sample)):
        loc = root / slot
        loc.mkdir(parents=True)
        (loc / "atoms.npz").write_bytes((loader / "atoms.npz").read_bytes())
        atomic_json(loc / "record.json", item)
    test = tmp_path / "fixture.json"
    atomic_json(test, {"vectors": 31584})
    monkeypatch.setattr(pkg.results, "REPORT", test)
    monkeypatch.setattr(pkg.seat, "AUDIT", test)
    monkeypatch.setattr(pkg.seat, "tasks", lambda p: iter([(0, stage.fingerprint(p), obs)]))
    monkeypatch.setattr(pkg, "inputs", lambda: {"test.json": test})

    def compare(p, proof, rows):
        assert p == plan and rows == [sample]
        return proof

    monkeypatch.setattr(pkg.results, "summary", compare)
    monkeypatch.setattr(pkg.extra, "summary", compare)
    monkeypatch.setattr(pkg.extra, "AUDIT", test)
    monkeypatch.setattr(pkg.extra, "OUT", test)
    monkeypatch.setattr(pkg, "repair_files", lambda: {"repair_plan": test})
    repairs = plan if with_repairs else None
    res = pkg.staged(target, root, plan, repairs, root)
    expected = {"diagnostic": 1, "test": 1}
    if with_repairs:
        expected["repair"] = 1
        assert "002/league" in (target / "README.md").read_text()
    assert res["counts"]["trials"] == expected
    pin = digest(target / "manifest.json")
    recovered = pkg.audit(target, pin, plan, repairs)
    assert recovered["rows"] == 1
    if with_repairs:
        assert recovered["repairs"]["rows"] == 1 and recovered["repairs"]["vectors"] == 31584
    with pytest.raises(ValueError, match="splits"):
        pkg.audit(target, pin, plan, None if with_repairs else plan)
    with pytest.raises(ValueError):
        pkg.audit(target, "1" * 64, plan)
