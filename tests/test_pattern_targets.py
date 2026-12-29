"""Verify teacher tensor dimensions and the assignment to windows across tooth zero."""

import numpy as np
import pytest

from nanollm.workshop import pattern_teacher as t


def test_reward_indexing(monkeypatch):
    rng = np.random.default_rng(12)
    raw = rng.integers(-100, 100, size=(16 + 255, 38), dtype="<i4")
    raw[0, 12] = t.c.encode("gap")
    tab = t.c.Panel("train", ((0, 15),) + ((),) * 255, raw)
    labels, _ = t.teacher.solve(tab, set())
    monkeypatch.setattr(
        t, "restore", lambda pin: {"solutions": {"targets": labels}, "training": "training"}
    )
    monkeypatch.setattr(t.sweeps, "validate", lambda *a: None)
    monkeypatch.setattr(t, "panel", lambda root, i: tab)
    monkeypatch.setattr(t, "excluded", set)
    monkeypatch.setitem(t.game.SIZE, "train", 1)
    actions, window = t.rewards("x", "key")
    assert actions.shape == (16, 16)
    assert window.shape == (16, 8, 16, 256)
    assert window.max() > 0
    labels[1]["cost"] += 1
    with pytest.raises(ValueError, match="equilibrium"):
        t.rewards("x", "key")


def test_no_controls_without_data(monkeypatch):
    monkeypatch.setattr(t, "excluded", set)
    with pytest.raises(ValueError, match="Missing"):
        t.check_targets({"solutions": {"targets": [], "register": {}}})
