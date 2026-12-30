"""Every move receives a direct check, including numerical failures."""

import hashlib
from copy import deepcopy

import numpy as np
import pytest

from nanollm.workshop import new_loads as l


def sample():
    job = (
        dict(id="spiral.003"),
        dict(id="spiral.003", parent="a" * 64, pairs=[[0, 1]] * 20),
        dict(required=l.NEEDED),
    )
    field = np.full((20, 16), 100, dtype="<i8")
    field[4] = l.jobs.table.FAILED
    meta = dict(
        id=job[0]["id"],
        parent=job[1]["parent"],
        moves=20,
        raw=hashlib.sha256(field.tobytes()).hexdigest(),
        rebuilt=list(range(20)),
        failed=[[4, l.jobs.f.NUMERICAL[0]]],
        repeated_controls=[],
        near_rounding=[],
        revised=[],
        sensitive=False,
        transfer={},
        max_relative_error=1e-12,
    )
    return job, "b" * 64, dict(details=meta, gains=field.tolist())


def test_missing_direct():
    job, tag, item = sample()
    key, values = l.validation(job, tag, item)
    assert len(key) == 64 and np.all(values[4] == l.jobs.table.FAILED)
    for k, v in (
        ("rebuilt", list(range(19))),
        ("failed", []),
        ("max_relative_error", 1.0),
        ("id", "vault.002"),
        ("repeated_controls", [0]),
    ):
        changed = deepcopy(item)
        changed["details"][k] = v
        with pytest.raises(ValueError):
            l.validation(job, tag, changed)
    for val in (True, 2.3, 0):
        changed = deepcopy(item)
        changed["gains"][1][7] = val
        with pytest.raises(ValueError):
            l.validation(job, tag, changed)


def test_measurement_order(tmp_path, monkeypatch):
    tasks = [(i, {"pairs": list(range(20))}, {}) for i in range(6)]
    monkeypatch.setattr(l, "requests", lambda x: list(tasks))
    monkeypatch.setattr(l, "identity", lambda x: dict(plan=x))
    observed = []

    def run(work, tag, root, stage, mode, reserve, workers):
        observed.append([p for p, _, _ in work])

    monkeypatch.setattr(l.jobs, "generate", run)
    for mode in ("record", "repeat"):
        l.measure("x", mode, tmp_path, 1, 1)
    assert observed == [list(range(6)), list(reversed(range(6)))]
    with pytest.raises(ValueError):
        l.measure("x", "other", tmp_path, 1, 1)


def test_needs_votes(tmp_path, monkeypatch):
    f = tmp_path / "votes.json"
    monkeypatch.setattr(l, "VOTES", f)
    f.write_text('{"plan":"b"}')
    with pytest.raises(ValueError):
        l.records("a", l.digest(f), tmp_path)
    with pytest.raises(ValueError):
        l.records("b", "c" * 64, tmp_path)


def test_sealed():
    if not l.REPORT.exists():
        pytest.skip("No public table yet")
    gains = l.measured(l.digest(l.w.PLAN), l.digest(l.VOTES), l.digest(l.REPORT))
    assert gains.shape == (96, 20, 16)
