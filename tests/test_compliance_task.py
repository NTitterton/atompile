"""Map the mobile fixture back to the original ordering. Never write over a state."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def task(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import compliance

    return compliance


def test_all_drawings(task):
    cfg, plan = task.inputs()
    assert len(cfg["bodies"]) == 11
    fixture = None
    for key in cfg["bodies"]:
        r = task.f.fleet()[key].machine.follower
        fields = task.initial.fixture(r)
        z, x, _, hub, rim = fields
        assert len(z) == plan["drawings"][key]["follower_atoms"]
        h = task.f.c.radii(r.atoms.xyz) <= cfg["hub_A"]
        order = np.r_[np.flatnonzero(h), np.flatnonzero(~h)]
        task.check(fields, order, r)
        support = tuple((z[m].tobytes(), x[m].tobytes()) for m in (hub, rim))
        if fixture is not None:
            assert support == fixture
        fixture = support
        if key == "reference":
            guide = task.model.field(fields)
            q = guide.zeros()
            assert np.array_equal(guide.position(q)[1], x)
            q[-1] = 0.5
            y = guide.position(q)[1]
            assert np.array_equal(x[hub], y[hub])
            assert np.any(y[rim] != x[rim])
            assert np.any(y[guide.free] != x[guide.free])


def test_save_and_restore(task, tmp_path):
    from numpy.testing import assert_array_equal

    x = np.arange(15, dtype=float).reshape(5, 3)
    order = np.array([0, 3, 1, 4, 2])
    raw = task.state_bytes(order, x[order], -x[order])
    path = task.state_file(tmp_path, "reference", 0)
    task.save(path, raw)
    task.save(path, raw)
    restored = np.frombuffer(path.read_bytes(), "<f8").reshape(-1, 6)
    assert_array_equal(restored[:, :3], x)
    assert_array_equal(restored[:, 3:], -x)
    with pytest.raises(ValueError, match="Different"):
        task.save(path, b"different")
    with pytest.raises(ValueError, match="state arrays"):
        task.state_bytes(np.ones(5, dtype=int), x, -x)
    with pytest.raises(ValueError, match="state key"):
        task.state_file(tmp_path, "../other", 1)
    with pytest.raises(ValueError, match="state key"):
        task.state_file(tmp_path, "reference", 9)
