"""Overlap launch and replay only on different groups."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def helper(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import repeat_rim_groups as mod

    m = mod.m
    plan, stamp = m.identity(m.SEAL, simulate=False)
    prior = m.previous()
    keys = [("5fs", "963.ring", "fixed", k) for k in (1, 2, 3)]
    original = m.group
    simulated = []

    def group(key, saved=None):
        if saved is None:
            simulated.append(key)
            return deepcopy(prior[key])
        return original(key, saved)

    def identity(pin, *, simulate):
        assert pin == m.SEAL and simulate
        return dict(plan, launches=24, prior_launches=8), stamp

    monkeypatch.setattr(m, "identity", identity)
    monkeypatch.setattr(m, "previous", lambda: {keys[0]: prior[keys[0]]})
    monkeypatch.setattr(m, "keys", lambda data: iter(keys))
    monkeypatch.setattr(m, "group", group)
    return mod, keys, stamp, simulated


def test_interleaved(helper, tmp_path):
    mod, keys, stamp, simulated = helper
    m = mod.m
    (tmp_path / "measure").mkdir()
    first = m.visit(tmp_path, "measure", keys[1], stamp, 1, {})
    with pytest.raises(ValueError, match="Incomplete"):
        mod.repeat(m.SEAL, tmp_path, 0, 3, 1, 2)
    assert simulated == keys[1:2]
    assert mod.repeat(m.SEAL, tmp_path, 1, 2, 1, 2) == first
    assert simulated == [keys[1], keys[1]]
    assert mod.repeat(m.SEAL, tmp_path, 1, 2, 1, 1) == first
    assert len(simulated) == 2
    with pytest.raises(ValueError):
        m.run(m.SEAL, tmp_path, "repeat", 1, 1)
    m.visit(tmp_path, "measure", keys[2], stamp, 1, {})
    m.run(m.SEAL, tmp_path, "repeat", 1, 1)
    assert sorted(simulated) == sorted([*keys[1:], *keys])
    m.inventory(tmp_path, "repeat", keys, m.previous())


def test_preflight(helper, tmp_path):
    mod, keys, stamp, simulated = helper
    m = mod.m
    for a, b, w in ((0, 0, 1), (-1, 1, 1), (2, 1, 1), (0, 4, 1), (0, 1, 0), (0, True, 1)):
        with pytest.raises(ValueError, match="Invalid group"):
            mod.repeat(m.SEAL, tmp_path, a, b, 0, w)
    (tmp_path / "measure").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="storage"):
        mod.repeat(m.SEAL, tmp_path, 0, 1, 1, 1)
    assert simulated == []


def test_two_separate_first_passes(helper, tmp_path):
    mod, keys, stamp, simulated = helper
    m = mod.m
    with pytest.raises(ValueError, match="Invalid phase"):
        mod.segment(m.SEAL, tmp_path, 0, 3, 1, 1, "extra")
    tail = mod.segment(m.SEAL, tmp_path, 2, 3, 1, 1, "measure")
    assert tail > 0 and simulated == [keys[2]]
    with pytest.raises(ValueError, match="Incomplete"):
        mod.repeat(m.SEAL, tmp_path, 1, 3, 1, 1)
    assert mod.repeat(m.SEAL, tmp_path, 2, 3, 1, 1) == tail
    assert mod.segment(m.SEAL, tmp_path, 0, 2, 1, 1, "measure") > 0
    assert simulated == [keys[2], keys[2], keys[1]]
    m.run(m.SEAL, tmp_path, "measure", 1, 2)
    assert len(simulated) == 3
    m.run(m.SEAL, tmp_path, "repeat", 1, 1)
    assert simulated[3:] == keys[:2]
    for phase in m.STAGES:
        m.inventory(tmp_path, phase, keys, m.previous())
