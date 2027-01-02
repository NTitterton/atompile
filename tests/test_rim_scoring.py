"""An entry with no new wheels needs no solver calls or private results."""

import numpy as np
import pytest

from nanollm.workshop import submitted_rims as job


def test_existing(tmp_path, monkeypatch):
    own = job.own
    base = own.d.REFERENCE
    draw = [base] * 120
    entry = {"frames": [draw, draw, draw]}
    public = {k: [draw] for k in own.e.PLAYERS}
    empty = own.g.score.Result((0,) * 5, np.empty((0, 3), np.int64), "1" * 64)
    rows = {base: {k: empty for k in own.f.PANELS["fine"]}}
    context = entry, public, {"invalid": []}, rows, set(), set()
    plan = own.allocation(draw, set(), rows)
    prepared = (plan, {"entry": "a" * 64}, context)

    def no_motion(*a, **kw):
        raise AssertionError("A complete public row needs no simulation")

    monkeypatch.setattr(job.run, "measure", no_motion)
    for phase in job.PHASES:
        job.measure(tmp_path, phase, prepared, tmp_path / "missing", 1, 0, 1.0)
    assert not list(tmp_path.iterdir())
    info = job.collect(tmp_path, "record", prepared, 1.0)
    assert info["repeated"] == 0 and info["summary"]["credit"] == 0
    assert job.collect(tmp_path, "verify", prepared, 1.0) == info
    pin = own.d.stamp(info)
    assert job.collect(tmp_path, "check", prepared, 1.0, pin) == info
    with pytest.raises(ValueError):
        job.collect(tmp_path, "record", prepared, 1.0)
    with pytest.raises(ValueError):
        job.collect(tmp_path, "check", prepared, 1.0, "e" * 64)
    (tmp_path / own.EXTRA).write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        job.collect(tmp_path, "verify", prepared, 1.0)


def test_empty_and_conflicting_roots(tmp_path):
    with pytest.raises(ValueError):
        job.submit(tmp_path, [], False, 1.0)
    with pytest.raises(ValueError):
        job.submit(tmp_path / "test", [], False, 1.0)
    with pytest.raises(ValueError):
        job.prepare(tmp_path, "a" * 64, "f" * 64)
