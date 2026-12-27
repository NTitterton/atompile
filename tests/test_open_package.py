"""Check traces, parent IDs and step ranges without requiring new simulations."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot


@pytest.fixture
def pkg(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import open_package

    return open_package


def test_positions_in_release(pkg):
    p = pkg
    cfg, _, _, jobs, book, tables = p.exp.settings()
    f = t = n = 0
    runs = []
    for job in jobs:
        sample = dict(**book[job.parent.name], prior_torque_ev=1.0)
        row = p.metadata(cfg, job, sample, "origin", f, t)
        intervals = p.intervals(job, sample)
        assert row["run"] == job.name and row["parent_run"] == job.parent.name
        assert row["switch_ps"] == (24.5 if job.donor else 0.5)
        assert row["donor_run"] == job.donor
        assert row["inherited_blocks"] == (97 if job.donor else 0)
        assert "gain" not in row and row["reference_gain"] == 10
        assert len(tables[job.name]) == 73
        assert len(intervals) == row["intervals"] == 72
        assert sum(r["scheduled"] for r in intervals) == (23 if job.donor else 72)
        assert intervals[-1]["end_step"] + 1 == row["samples"]
        assert p.study.file(Path("r"), Path("a"), Path("b"), job, 0).is_relative_to("a")
        assert p.study.file(Path("r"), Path("a"), Path("b"), job, job.branch).is_relative_to("r")
        if job.donor:
            assert p.study.file(Path("r"), Path("a"), Path("b"), job, 97).is_relative_to("b")
        f += row["frames"]
        t += row["samples"]
        n += len(intervals)
        runs.append(row)
    assert (f, t, n) == (870, 1620006, 432)
    table = p.prior.run_table(runs)
    assert table.schema.field("donor_run").type == pa.string()
    assert table.column("donor_run").null_count == 4
    assert len(set(map(p.provenance, p.SOURCES))) == len(p.SOURCES)
    with pytest.raises(ValueError, match="Truncated"):
        p.totals({"runs": {"train": 6}})


def test_checkpoints_follow_the_correct_run(tmp_path, pkg):
    p = pkg
    cfg, _, _, jobs, *_ = p.exp.settings()
    src = replace(jobs[0].parent.source, blocks=2, count=2)
    job = p.exp.Treatment(p.exp.pitch.Branch(src, "instant", 2), "constant")
    raw = tmp_path / "first"
    root = tmp_path / "treatment"
    histories = tmp_path / "longer"
    package = Package(tmp_path / "data")
    x = p.base.parts(cfg, src.program)[0].positions()
    start = dict(x=x, f=np.zeros_like(x), info=dict(minimization=dict(final_ev=0.0)), key="origin")
    system, state, key = p.reader.setup(cfg, src, start, {})
    prior = state.command
    for k in range(3):
        state.step = k * 2
        z = np.tile(np.asarray(system.row(state)), (1 if not k else 2, 1))
        file = p.study.file(root, raw, histories, job, k)
        p.base.save_state(file, dict(previous=key, block=k), state, z)
        key = p.base.get(file)[1]
    records = list(p.study.chain(root, raw, histories, job))
    trace = np.concatenate([a["trace"] for _, _, a in records])
    item = dict(
        frames=[dict(proof=k) for _, k, _ in records],
        trace=p.study.ck.hash_arrays(trace),
        metrics=dict(intervals=[{}]),
        prior_torque_ev=prior,
    )
    with pytest.raises(ValueError, match="scalar"):
        p.encode(package, job, dict(item, trace="wrong"), 0, root, raw, histories)
    p.encode(package, job, item, 0, root, raw, histories)
    row = p.metadata(cfg, job, item, "origin", 0, 0)
    p.writer.store(package, "runs", p.prior.run_table([row]))
    package.finish(p.CARD, "Test", "runs", dict(SOURCE="example", VECTORS="three frames"))
    db = Snapshot(package.path, sha256=digest(package.path / "manifest.json"))
    fields = p.data.read_trace(db, job.name)
    restored = np.column_stack([fields[col] for col in p.launch.COLUMNS])
    np.testing.assert_array_equal(restored, trace)
    recovered = p.reader.blocks(db, p.prior.label(p.branch(job)), row, restored)
    for a, b in zip(records, recovered, strict=True):
        assert a[:2] == b[:2]
        assert a[2].keys() == b[2].keys()
        for k in a[2]:
            np.testing.assert_array_equal(a[2][k], b[2][k])


def test_open_loop_table_comparison(pkg):
    import open_intervals as small

    from atompile import pitch
    from nanollm.mechanics import EV_TO_PN_NM

    p = pkg
    cfg, _, _, jobs, book, tables = p.exp.settings()
    feedback = {}
    for b in p.exp.pitch.conditions()[-1]:
        source = book[b.name]
        feedback[b.name] = pitch.decode(
            p.prior.metadata(cfg, b, source, "original", 0, 0), p.prior.intervals(b, source)
        )
    # Algebra control. The records still have their original outcomes. Only the
    # scheduled torque is changed, so every estimated effect of the exchange is zero.
    results = {}
    for job in jobs:
        history = book[job.parent.name]
        torque = (
            history["metrics"]["intervals"][job.branch // 2]["command"]
            * job.parent.source.load
            / EV_TO_PN_NM
        )
        item = dict(**history, prior_torque_ev=torque)
        run = p.metadata(cfg, job, item, "original", 0, 0)
        rows = p.intervals(job, item)
        for i, row in enumerate(rows):
            row["command"] = tables[job.name][i]
        results[job.name] = small.read_one(run, rows, feedback)
        with pytest.raises(ValueError, match="donor"):
            small.read_one(dict(run, donor_run=job.parent.name), rows, feedback)
        rows[job.branch // 2]["command"] += 0.01
        with pytest.raises(ValueError, match="sequence"):
            small.read_one(run, rows, feedback)
        rows[job.branch // 2]["command"] = tables[job.name][job.branch // 2]
        rows[0]["output"] += 1.0
        with pytest.raises(ValueError, match="Motion"):
            small.read_one(run, rows, feedback)
    paired = small.paired(feedback, results)
    assert paired["commands"] == 0
    assert paired["history_and_step"] == paired["total"] != 0
    assert paired["constant_minus_instant"] == {"refined": 0.0, "coarse": 0.0}
    results.pop(job.name)
    with pytest.raises(ValueError):
        small.paired(feedback, results)
