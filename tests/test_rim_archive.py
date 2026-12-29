"""Check public records against an incomplete but well-defined practice exercise."""

from pathlib import Path

import pyarrow as pa
import pytest

from atompile.snapshot import Snapshot
from nanollm.workshop import rim_archive as a


def test_mixed_sources():
    files = a.sources()
    assert len(files) == len(set(files.values())) == 18
    assert files["small-rim.json"] == a.d.RESULTS
    assert files["rules-small-rim.json"] == a.d.CONFIG
    assert files["mixed-teeth.json"] == a.design.t.INVENTORY
    assert files["rules-mixed-teeth.json"] == a.design.t.SPEC
    assert all("/" not in k and isinstance(v, Path) for k, v in files.items())


def test_interrupted_trials(monkeypatch, tmp_path):
    """36 synthetic stops plus four previous trials expose mistakes in cycle offsets."""
    controls = a.signals.reused()
    plan = a.d.read(a.d.PLAN)
    stub = {"failure": "no equilibrium", "readings": []}
    raw = {k: stub for k in plan["drawings"] if k not in controls}
    fixture = a.d.read(a.archive.LIGHT)
    scores = {
        k: a.results.small_rim.elastic.assess(fixture, q) for k, q in (raw | controls).items()
    }
    cycle_report = dict(plan=a.design.SMALL, points=0)
    known = {a.d.CYCLES: cycle_report, a.d.RESULTS: dict(elastic=scores)}
    real = a.d.read
    monkeypatch.setattr(a.d, "read", lambda p: known[p] if p in known else real(p))
    monkeypatch.setattr(a.archive, "compressed", lambda *args: raw)
    t, cyc, readings = a.signals.trials()
    assert (len(t), len(cyc), len(readings)) == (40, 36, 40)
    pkg = a.Package(tmp_path / "archive")
    a.package.store(pkg, "trials", "size", "all", t)
    a.package.store(pkg, "cycles", "size", "earlier", cyc)
    card = tmp_path / "note.md"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "Test", "cycles", {})
    db = Snapshot(pkg.path)
    old, new = a.results.cycles(db, fixture)
    assert old == {k: q["readings"] for k, q in controls.items()}
    assert new == raw
    a.same(db, "cycles", "size", cyc)
    with pytest.raises(ValueError, match="cycles"):
        a.same(db, "cycles", "size", cyc.slice(1))
    with pytest.raises(ValueError, match="inventory"):
        a.api.evidence(pkg.path, sha256=db.sha256)
    data = t.to_pylist()
    data[-1]["offset"] += 1

    class Corrupt:
        def batches(self, key, part):
            assert part == "size"
            if key == "trials":
                return pa.Table.from_pylist(data, schema=t.schema).to_batches()
            return db.batches(key, part)

    with pytest.raises(ValueError, match="cycle"):
        a.results.cycles(Corrupt(), fixture)
    cycle_report["points"] = 1
    with pytest.raises(ValueError, match="number"):
        a.signals.trials()
