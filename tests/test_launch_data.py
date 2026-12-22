"""Round-trip restart blocks through the small and large Arrow tables."""

import importlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.bevel import launch_checks as checks
from nanollm.bevel import launch_data as data


def test_reference_flags():
    sites, edges = data.reference()
    assert (len(sites), len(edges)) == (10092, 14810)
    labels = sites["actuation"].to_pylist()
    assert [labels.count(k) for k in ("motor", "load", "fixed", "free")] == [435, 435, 112, 9110]
    assert all(labels[i] == "free" for i, flag in enumerate(sites["rim"].to_pylist()) if flag)


def small(check, cfg, folder, pkg):
    b = check.experiment
    p = check.package
    meta = []
    keep = []
    a = cfg["assemblies"]["center"]
    assert a == {"drive": 1.625, "output": 1.125}
    des, _ = b.parts(cfg, 40)
    x = des.positions()
    source = dict(
        info=dict(minimization=dict(final_ev=0.0), build=dict()),
        x=x,
        f=np.zeros_like(x),
        key="basis",
    )
    key = b.fingerprint(b.spec(cfg))
    heat = {}
    frames = samples = 0
    for i, j in enumerate(
        j for j in b.schedule(cfg) if j.name in {"center-warm-a-heat", "p41-warm-a-forward"}
    ):
        system, s, parent = check.setup(cfg, j, source, heat)

        def force(pos):
            delta = pos - x
            return 0.5 * float((delta**2).sum()), -delta

        rows = []
        chunks = []
        previous = parent
        for k in range(j.blocks + 1):
            trace = np.array([system.row(s)]) if not k else b.step(system, s, force, cfg, j, k)
            path = b.block_path(folder, j, k)
            header = dict(
                plan=key,
                job=asdict(j),
                build={},
                block=k,
                previous=previous,
                reload_error=[0.0, 0.0] if k else None,
            )
            b.save_state(path, header, s, trace)
            rows.append(trace)
            info, previous, arrays = b.get(path)
            raw = b.read(path)["data"]
            chunks.append(p.frame(j, k, info, trace[-1, 0], arrays, raw))
        if j.heat:
            heat[j.assembly, j.seed] = (previous, s)
        table = pa.Table.from_pylist(chunks, schema=data.CHECKPOINT)
        p.store(pkg, "frames", table, i)
        trace = np.concatenate(rows)
        p.store(pkg, "steps", p.trace_table(j.name, trace), i)
        m = p.metadata(
            cfg, j, dict(trace=checks.hash_arrays(trace), source=parent), frames, samples
        )
        meta.append(m)
        keep.append((j, m, s, trace))
        frames += j.blocks + 1
        samples += len(trace)
    p.store(pkg, "runs", pa.Table.from_pylist(meta))
    pkg.finish(p.CARD, "Staging", "runs", dict(VECTORS="example", SOURCE="sample"))
    return keep


def test_short_thermal_and_driven_records(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    check = importlib.import_module("check_launch")
    cfg = check.experiment.settings()
    cfg["duty"].update(duration_ps=0.002, checkpoint_ps=0.001)
    cfg["heating"].update(duration_ps=0.002)
    raw = tmp_path / "raw"
    pkg = Package(tmp_path / "snapshot")
    keep = small(check, cfg, raw, pkg)
    db = Snapshot(pkg.path, sha256=digest(pkg.path / "manifest.json"))
    assert db.counts["frames"] == dict(train=6)
    assert len(list(data.frames(db, offset=2, take=3))) == 3
    for job, meta, last, trace in keep:
        assert data.find(db, job.name) == meta
        frames = list(data.read_frames(db, job.name))
        np.testing.assert_array_equal(frames[-1].positions, last.x)
        np.testing.assert_array_equal(frames[-1].velocities, last.v)
        np.testing.assert_array_equal(frames[-1].forces, last.f)
        steps = data.read_trace(db, job.name)
        np.testing.assert_array_equal(np.column_stack(tuple(steps.values())), trace)
        loaded = check.blocks(db, job, meta, trace)
        for a, b in zip(loaded, check.audit.directory_blocks(raw, job), strict=True):
            assert a[:2] == b[:2]
            for k, v in a[2].items():
                np.testing.assert_array_equal(v, b[2][k])
    with pytest.raises(ValueError, match="Unknown"):
        data.find(db, "absent")
    frame = pa.Table.from_batches(list(db.batches("frames", "train", take=1)))
    wrong = frame.set_column(frame.schema.get_field_index("sha256"), "sha256", pa.array(["0" * 64]))
    with pytest.raises(ValueError, match="Changed frame"):
        data.Frame.read(wrong.to_batches()[0], 0)


def test_reference_arrays(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    check = importlib.import_module("check_launch")
    a = "shifted"
    info = {"minimization": {"energy_ev": 7.0, "final_ev": 3.0}}
    record = dict(info=info, arrays="example")
    rng = np.random.default_rng(81)
    array = {k: rng.normal(size=(data.N, 3)) for k in ("start", "relaxed", "force", "final_force")}
    array["history"] = rng.normal(size=(21, 2))
    item = check.package.relaxation(a, record, array)
    table = pa.Table.from_pylist([item], schema=data.RELAXED)
    pkg = Package(tmp_path / "snapshot")
    check.package.store(pkg, "relaxations", table)
    (pkg.path / "manifest.json").write_text(json.dumps(dict(files=pkg.files, counts=pkg.totals)))
    db = Snapshot(pkg.path)
    ((metadata, restored),) = list(check.relaxed(db))
    assert metadata["assembly"] == a and metadata["energy_ev"] == 7.0
    for k, v in array.items():
        np.testing.assert_array_equal(v, restored[k])
