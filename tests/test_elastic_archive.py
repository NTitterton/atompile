"""Test measured diagnostics on disk, including table selection and result replay."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile.snapshot import Snapshot
from nanollm.workshop import elastic_archive as p


@pytest.mark.parametrize("name", ["probes", "twists", "wide"])
def test_probes_roundtrip(tmp_path, name):
    for key, tag, t in p.diag.observations():
        if key != name:
            continue
        dest = tmp_path / (key + "-" + tag + ".parquet")
        pq.write_table(t, dest)
        restored = pq.read_table(dest, use_threads=False)
        assert restored.equals(t)
        row = restored.slice(0, 1).to_pylist()[0]
        if name == "probes":
            p.diag.verify_probes(row)
            row["energy_eV"][0][0] += 0.002
            with pytest.raises(ValueError, match="Different state"):
                p.diag.verify_probes(row)


def test_read_trials(tmp_path):
    """Exercise offsets and grading without atom arrays or the store of raw states."""
    pkg = p.Package(tmp_path / "edition")
    for study in ("lighter", "control"):
        runs = list(p.points.runs(study))
        trials, scalars = p.points.measurements(runs)
        p.package.store(pkg, "trials", study, study, trials)
        for i, case in enumerate(runs):
            table = pa.Table.from_pylist(case.scalar, schema=p.points.READINGS)
            p.package.store(pkg, "readings", study, f"{study}-{i:03d}", table)
    card = tmp_path / "body.md"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "Test", "trials", {})
    db = Snapshot(pkg.path)
    for study in ("lighter", "control"):
        for q in p.api.trials(db, study):
            measurements = list(p.api.subset(db, "readings", q))
            observed = p.api.inspect_readings(q, measurements)
            assert p.api.grade(q, observed, p.points.settings()) == json.loads(q["result_json"])
        p.same(db, "trials", study, p.points.measurements(list(p.points.runs(study)))[0])
    with pytest.raises(ValueError):
        p.api.evidence(pkg.path, sha256=db.sha256)
    with pytest.raises(ValueError):
        list(p.api.trials(db, "unknown"))


def test_schedule_changed():
    first = next(p.points.runs("control"))
    readings = list(reversed(first.scalar))
    with pytest.raises(ValueError):
        p.api.inspect_readings(first.trial, readings)
    with pytest.raises(ValueError):
        p.api.observation(first.scalar[1], True)
    with pytest.raises(ValueError):
        p.api.observation(dict(first.scalar[0], external_force_pN=None), False)


def test_exact_repeats_with_terminal_failure():
    trials = [
        dict(id="short", sites=8, saved=1, failure="guard"),
        dict(id="empty", sites=7, saved=0, failure="guard"),
        dict(id="ok", sites=9, saved=2, failure=None),
    ]
    rows = [
        dict(id=k, step=n, state_sha256=q * 64)
        for k, n, q in [("short", "zero", "a"), ("ok", "zero", "b"), ("ok", "2.500", "c")]
    ]
    checks = [
        ["short", "zero.bin", 384, "a" * 64],
        ["ok", "zero.bin", 432, "b" * 64],
        ["ok", "2.500.bin", 432, "c" * 64],
    ]
    audit = dict(inputs={}, measurements={}, states={k["id"]: {} for k in trials})
    report = dict(
        inputs={},
        measurements={},
        states=3,
        state_bytes=1248,
        states_sha256=p.hashlib.sha256(p.archive.c.encode(checks)).hexdigest(),
        partial={
            "short": dict(failure="guard", partial=1),
            "empty": dict(failure="guard", partial=0),
        },
    )
    p.repetitions(trials, rows, report, audit)
    for altered in [
        dict(report, partial={}),
        dict(report, state_bytes=1247),
        dict(report, measurements={"wrong": 1}),
    ]:
        with pytest.raises(ValueError):
            p.repetitions(trials, rows, altered, audit)
    with pytest.raises(ValueError):
        p.repetitions(trials, rows[::-1], report, audit)
