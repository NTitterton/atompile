"""Read all sparse controllers from the paired measure and repeat records."""

import numpy as np
import pytest

from scripts.workshop import sparse_feedback as run


def test_replay_at_command_boundary():
    records = np.arange(18 * 8, dtype=np.float64).reshape(8, 18)
    prefix = records[:5].copy()
    prefix[-1, -1] = 0
    run.solver.equal_prefix(prefix, records)
    for i, j in ((3, -1), (4, 1), (0, 4)):
        changed = records.copy()
        changed[i, j] += 1e-6
        with pytest.raises(ValueError, match="earlier"):
            run.solver.equal_prefix(prefix, changed)


def test_starts():
    p, q = run.PHASES
    assert len(run.jobs(p)) == 192
    assert set(run.jobs(p)) == set(run.jobs(q))
    assert [k for k in run.jobs(p) if k[0] == run.api.fb.TRAIN[0]] == []
    assert run.jobs(q) == run.jobs(p)[::-1]


def test_rebuild_measured():
    if not run.OUT.is_file():
        pytest.skip("Awaiting both traversals")
    _, earlier, expected, identity, signal = run.prepare(False)
    records = run.store.read(run.RAW, run.store.LIMIT)
    observed = run.evaluate(records, earlier, expected, signal)
    doc = dict(**identity, archive=run.digest(run.RAW), payload=run.hash_of(records), **observed)
    assert run.encode(doc) == run.OUT.read_bytes()
    assert observed["attempts"] == observed["repeated"] == 2112
    for name in run.api.NAMES:
        stats = doc["grades"][name]
        assert stats["methods"]["live"]["passing"] == 128
        assert stats["methods"]["step"]["passing"] == 112
        assert stats["retains_all"] == (12 in stats["complete_intervals_ps"])
