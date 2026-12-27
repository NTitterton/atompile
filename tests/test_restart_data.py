"""Recover the integrated field and all four neural predictions from Arrow."""

import importlib

import numpy as np
import pyarrow as pa
import pytest
from test_bevel_restart import code, prepared, synthetic  # noqa: F401

from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.bevel import launch_checks as ck
from nanollm.bevel import launch_data, restart_data
from nanollm.bevel import restart as r


@pytest.fixture
def packaged(prepared, tmp_path):  # noqa: F811
    p = importlib.import_module("restart_package")
    sys, job, data = prepared
    pkg = Package(tmp_path / "sample")
    for k, t in zip(("sites", "bonds"), launch_data.reference(), strict=True):
        p.parent.store(pkg, k, t)
    jobs = [job, r.jobs()[4]]
    runs = []
    part = 0
    for j in jobs:
        rows = []
        state = None
        for k in range(3):

            def fn(x, model=j.model, step=k):
                if model == "airebo":
                    return r.Field.classical(0.0, data["f"])
                return synthetic(0.01 * (1 + step))

            state, field = p.experiment.advance(sys, data, state, fn)
            stored = {k: getattr(state, k).copy() for k in ("x", "v", "angle", "rate")}
            rows.append((field, np.asarray(sys.row(state)), stored, "proof"))
        trace = np.stack([v[1] for v in rows])
        item = {
            "check": {"trace": ck.hash_arrays(trace)},
            "outcome": {"data_sha256": "pilot", "restart_sha256": p.analyze.source(data)},
        }
        meta = p.metadata(j, item, 3 * len(runs), 0)
        meta.update(frames=3, samples=3, member_rows=0 if j.model == "airebo" else 12)
        part = p.write_branch(pkg, meta, iter(rows), part)
        runs.append(meta)
    p.parent.store(pkg, "runs", pa.Table.from_pylist(runs))
    card = tmp_path / "test.md"
    card.write_text("# Sample\n\n{{COUNTS}}")
    pkg.finish(card, "Short trajectories", "runs", {})
    db = Snapshot(pkg.path, sha256=digest(pkg.path / "manifest.json"))
    return p, db, jobs, data


def test_both_restarts(packaged):
    p, db, jobs, initial = packaged
    for j in jobs:
        system = p.engine(j, initial)
        raw = list(p.replay_steps(db, j, system, initial))
        assert len(raw) == 3
        ck.check_trace(system, np.stack([v[1] for v in raw]), False)
        if j.model == "ensemble":
            for k, (f, _, _) in enumerate(raw):
                assert np.array_equal(f.force, synthetic(0.01 * (1 + k)).force)
        else:
            assert raw[0][0].charge.size == 0
        with pytest.raises(ValueError, match="Incomplete continuation"):
            p.analyze.summarize(j, system, initial, raw)


def test_launch_and_member_are_linked(packaged, monkeypatch):
    p, db, jobs, _ = packaged
    meta = launch_data.find(db, jobs[1].name)
    raw = list(restart_data.members(db, meta))
    raw[0][1].force[0, 0, 0] += 1
    monkeypatch.setattr(restart_data, "members", lambda *args: iter(raw))
    with pytest.raises(ValueError, match="integrated frame"):
        next(restart_data.paired(db, jobs[1].name))


def test_mass_weighted_comparison(prepared):  # noqa: F811
    p = importlib.import_module("restart_package").analyze
    system, _, initial = prepared
    v = initial["v"]
    a = initial["reference"].copy()
    b = a[::2].copy()
    a[-1, 3] += system.trial.omega
    x = initial["x"].copy()
    x[~system.fixed, 0] += 0.1
    left = p.Endpoint(system, x, v, initial["f"], a)
    right = p.Endpoint(system, initial["x"], v, initial["f"], b)
    result = p.difference(left, right)
    assert result["position_rms_angstrom"] == pytest.approx(0.1)
    assert result["rate_delta"]["drive"] == pytest.approx(1.0)
    b[0, 4] *= -1
    with pytest.raises(ValueError, match="paired start"):
        p.difference(left, right)


def test_motion_labels_preserve_the_mean(packaged):
    pytest.importorskip("ase")
    from atompile.ase import iter_bevel_motion

    _, db, jobs, _ = packaged
    first, neural = jobs
    mean = next(iter_bevel_motion(db, neural.name))
    assert mean.info["force_model"] == restart_data.LABELS["ensemble"]
    members = [next(iter_bevel_motion(db, neural.name, member=k)) for k in range(4)]
    assert mean.get_potential_energy() == np.mean([q.get_potential_energy() for q in members])
    np.testing.assert_array_equal(
        mean.get_forces(), np.mean([q.get_forces() for q in members], axis=0)
    )
    for k, m in enumerate(members):
        assert m.info["member"] == k and m.info["trajectory_model"] == mean.info["force_model"]
        np.testing.assert_array_equal(m.positions, mean.positions)
        np.testing.assert_array_equal(m.get_charges(), synthetic().charge[k])
    with pytest.raises(ValueError, match="member"):
        next(iter_bevel_motion(db, first.name, member=0))
    with pytest.raises(ValueError, match="member"):
        next(iter_bevel_motion(db, neural.name, member=True))
