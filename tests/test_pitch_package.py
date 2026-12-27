"""Exercise both sides of the first half-ps and the 9 ps handoff."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot


@pytest.fixture
def pitch_io(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import pitch_package as p

    return p


def test_unheated_runs_share_launch_seed_type(pitch_io):
    table = pitch_io.run_table([dict(run="a", seed=None), dict(run="b", seed=None)])
    assert table.schema.field("seed").type == pa.int64()
    assert table.column("seed").to_pylist() == [None, None]
    with pytest.raises(ValueError, match="thermostat seed"):
        pitch_io.run_table([dict(seed=33)])


def test_offsets_and_conditions(pitch_io):
    p = pitch_io
    cfg, _, _, jobs = p.exp.conditions()
    f = t = actions = 0
    names = set()
    for b in jobs:
        item = dict(
            trace="trace", metrics=dict(intervals=[dict(time_ps=i * 0.5) for i in range(72)])
        )
        r = p.metadata(cfg, b, item, "origin", f, t)
        assert r["run"] == b.name and r["parent_run"] == b.source.name
        assert r["inherited_blocks"] == (36 if b.method == "instant" else 0)
        assert r["method"] == b.method and r["frames"] == 145
        assert r["assembly"] == "shifted" and r["pitch_ps"] == 36
        assert r["step_fs"] * r["steps_per_block"] == 250
        assert (r["frame_start"], r["sample_start"]) == (f, t)
        intervals = p.intervals(b, item)
        assert intervals[0]["start_step"] == 0
        assert intervals[-1]["end_step"] == r["samples"] - 1
        assert all(
            a["end_step"] == z["start_step"]
            for a, z in zip(intervals[:-1], intervals[1:], strict=True)
        )
        names.add(b.name)
        f += r["frames"]
        t += r["samples"]
        actions += len(intervals)
    assert (len(names), f, t, actions) == (8, 1160, 2160008, 576)
    assert len({p.provenance(f) for f in p.SOURCES}) == len(p.SOURCES)
    assert all(path.exists() for path in p.SOURCES if path.parent != Path("reports"))
    with pytest.raises(ValueError, match="Incomplete"):
        p.totals({"runs": {"train": 8}})


def test_restart_and_command_boundary(tmp_path, pitch_io):
    p = pitch_io
    cfg, _, _, jobs = p.exp.conditions()
    parent = replace(jobs[0].source, blocks=2, count=2)
    base = p.base
    raw = tmp_path / "parent"
    root = tmp_path / "new"
    pkg = Package(tmp_path / "tables")
    x = base.parts(cfg, parent.program)[0].positions()
    src = dict(info=dict(minimization=dict(final_ev=0.0)), x=x, f=np.zeros_like(x), key="origin")
    meta = []
    expected = []
    # A tiny archive tests the restart and vector tables independently of the
    # LAMMPS evaluations and physics checks in the full reader.
    for i, method in enumerate(("instant", "average")):
        branch = p.exp.Branch(parent, method, 2)
        system, s, key = p.reader.setup(cfg, parent, src, {})
        for k in range(3):
            if i == 1 and k == 0:
                continue
            s.step = 2 * k
            s.command = 0.0 if k < 2 else float(i)
            trace = np.repeat(np.asarray(system.row(s))[None, :], 1 if k == 0 else 2, axis=0)
            if k == 2:
                trace[0, p.launch.COLUMNS.index("command_ev")] = 0.0
            path = base.block_path(raw, parent, k) if i == 0 else p.exp.path(root, branch, k)
            base.save_state(path, dict(block=k, previous=key), s, trace)
            key = base.get(path)[1]
        frames = list(p.study.chain(root, raw, branch))
        z = np.concatenate([a["trace"] for _, _, a in frames])
        item = dict(
            frames=[dict(proof=k) for _, k, _ in frames],
            trace=p.ck.hash_arrays(z),
            metrics=dict(intervals=[{}]),
        )
        if not i:
            prior = item
        p.confirm_parent(branch, prior, item, z)
        with pytest.raises(ValueError, match="parent"):
            p.confirm_parent(branch, prior, dict(frames=[]), z)
        with pytest.raises(ValueError, match="energy"):
            p.encode(pkg, branch, dict(item, trace="wrong"), i, root, raw)
        p.encode(pkg, branch, item, i, root, raw)
        meta.append(p.metadata(cfg, branch, item, "origin", 3 * i, 5 * i))
        expected.append((branch, frames, z))
    p.launch_pkg.store(pkg, "runs", pa.Table.from_pylist(meta))
    pkg.finish(p.CARD, "Check", "runs", dict(SOURCE="fixture", VECTORS="tiny"))
    db = Snapshot(pkg.path, sha256=digest(pkg.path / "manifest.json"))
    starts = []
    for r, (branch, original, z) in zip(meta, expected, strict=True):
        series = p.data.read_trace(db, branch.name)
        trace = np.column_stack([series[k] for k in p.launch.COLUMNS])
        assert np.array_equal(trace, z)
        frames = list(p.reader.blocks(db, p.label(branch), r, trace))
        assert len(list(p.data.read_frames(db, branch.name))) == 3
        for a, b in zip(frames, original, strict=True):
            assert a[:2] == b[:2]
            for k, v in b[2].items():
                np.testing.assert_array_equal(a[2][k], v)
        starts.append(list(p.initial_motion(frames)))
    assert starts[0] == starts[1]
    frames[-1][2]["trace"][0, p.launch.COLUMNS.index("command_ev")] += 1
    assert starts[0] != list(p.initial_motion(frames))
