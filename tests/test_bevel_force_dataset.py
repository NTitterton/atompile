"""Exercise dense array round trips without any external potential or checkpoint."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.bevel import crosscheck as cc
from nanollm.bevel import force_stats, relaxed


@pytest.fixture
def pkg(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import bevel_force_package as release

    return release


def predicted(i):
    rng = np.random.default_rng(i + 1)
    p, f = rng.normal(size=(2, relaxed.N, 3))
    e = np.arange(4, dtype=np.float64)
    r = rng.normal(size=(4, relaxed.N, 3)).astype("f4")
    q = rng.normal(size=(4, relaxed.N)).astype("f4")
    meta = dict(
        state_id=relaxed.ident(i, 1280, "rigid"),
        peak=i,
        case=0,
        stage="testing",
        source_design=1858,
        direction=1,
        design=1280,
        support="rigid",
        pose_ps=0.5,
        angle_a_rad=0.0,
        angle_b_rad=1.0,
        energy_ev=-2.0,
        array_sha256=relaxed.array_id(p, f),
    )
    return cc.Prediction(relaxed.Frame(meta, p, f), e, r, q)


def test_round_trip_across_shards(pkg, tmp_path):
    directory = tmp_path / "snapshot"
    p = Package(directory)
    cases = [predicted(i) for i in range(4)]
    diag = [pkg.summary(force_stats.state(c.frame, c.energy, c.forces, c.charges)) for c in cases]
    pkg.store(p, "diagnostics", diag)
    pkg.chunk(p, 0, cases[:2])
    pkg.chunk(p, 1, cases[2:])
    card = tmp_path / "card.md"
    card.write_text("# Test\n\n{{COUNTS}}")
    p.finish(card, "Test", "diagnostics", {})
    db = Snapshot(directory, sha256=digest(directory / "manifest.json"))
    stored = pa.Table.from_batches(list(db.batches("diagnostics", "test"))).to_pylist()
    assert stored == diag
    replay = list(cc.predictions(db, offset=1, take=2))
    assert len(replay) == 2
    for a, b in zip(cases[1:3], replay, strict=True):
        assert a.frame.info == b.frame.info
        np.testing.assert_array_equal(a.frame.positions, b.frame.positions)
        np.testing.assert_array_equal(a.frame.forces, b.frame.forces)
        np.testing.assert_array_equal(a.energy, b.energy)
        np.testing.assert_array_equal(a.forces, b.forces)
        np.testing.assert_array_equal(a.charges, b.charges)


@pytest.mark.parametrize("column", ["source_sha256", "prediction_sha256", "state_id"])
def test_mismatched_geometry_or_prediction(column):
    one = predicted(2)
    row = one.row()
    row[column] = "other"
    batch = pa.Table.from_pylist([row], schema=cc.PREDICTIONS)
    with pytest.raises(ValueError):
        cc.decode(one.frame, batch, 0)
    one.frame.positions[1, 2] = 0
    with pytest.raises(ValueError):
        one.parent()


def test_distinct_plans_and_reports(pkg):
    assert len({pkg.target(path) for path in pkg.BASE_SOURCES}) == len(pkg.BASE_SOURCES)
