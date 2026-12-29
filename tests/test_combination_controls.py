"""Check the folds, exact probe accounting and immutable archives."""

import json

import numpy as np
import pytest

from nanollm.workshop import combination_controls as b

q = b.q


def test_fold():
    for pos in (0, 64, 528, 713, 1023):
        row = b.TRAIN[pos]
        assert b.nearest(row) == pos
        best = b.nearest(row, True)
        ref = b.TRAIN[best]
        assert ref.register == row.register
        assert b.site(ref) != b.site(row)
        assert best % 16 == pos % 16
    assert all(b.nearest(t) == q.game.nearest(t) for t in q.TEST)
    assert b.signed() == tuple(sign * v for v in range(713, 1139, 25) for sign in (1, -1))


def test_distinct_assumed_costs():
    # The constant cost shift applies on every load only after combining edits.
    terms = np.zeros((8, 16, 256), dtype=np.int64)
    f = q.Feedback.measure("0" * 16, terms, 1)
    scores = b.scores(f, terms, dict(single=f.draft, independent="3" * 16), f.draft, {4**16 - 1})
    totals = b.totals([scores, scores])
    assert totals["single"]["mean"] == 0
    assert totals["independent"]["max_error"] == 0
    assert totals["independent"]["illegal"] == 2
    assert totals["independent"]["worst"] == 36_000_000
    assert totals["single"]["matches"] == totals["independent"]["edits"] == 32
    terms[0, 0, -1] = 100
    with pytest.raises(ValueError, match="Unexpected interaction"):
        b.scores(f, terms, dict(separate="3" * 16), f.draft, set())


def test_read(tmp_path):
    path = tmp_path / "read.gz"
    data = [dict(gear="S8", cells=[[0, 3, 2, 5]])]
    key = b.seal(data, path, False)
    assert b.restore(path) == data
    assert b.seal(data, path, True) == key
    with pytest.raises(ValueError):
        b.seal([], path, True)
    with pytest.raises(ValueError):
        b.seal([], path, False)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        b.restore(link)


def test_plan():
    if not b.PLAN.exists():
        pytest.skip("Awaiting new requests")
    info = json.loads(b.PLAN.read_bytes())
    assert info == b.plan()
    assert len(info["tests"]) == 480
    assert info["probes"] == 49
    assert info["grids"] == [0, 1]
    for j, row in enumerate(info["tests"]):
        assert row["neighbor"] == b.nearest(q.TEST[j])
        assert q.game.read(row["draft"]) not in b.t.excluded()


def test_feedback():
    if not b.REPORT.exists():
        pytest.skip("Awaiting measured training observations")
    rows = b.observations("train", b.digest(b.REPORT))
    assert len(rows) == 1024
    assert len(set(p.draft for p in rows)) <= 8
    data = json.loads(b.REPORT.read_bytes())
    for mode in ("in_sample", "omitting_offsets"):
        totals = data[mode]
        for name in ("separate", "single", "draft"):
            assert totals[name]["requests"] == 1024
            assert totals[name]["max_error"] == totals[name]["different"] == 0
        assert totals["draft"]["mean"] >= totals["single"]["mean"] >= totals["separate"]["mean"]
    assert data["in_sample"]["target"]["exact"] == 1024
    assert set(data["omitting_offsets"]) == set(q.ARMS)
