"""Validate the rigid grid on the earlier controls and simulated checkpoints."""

from copy import deepcopy

import pytest

from nanollm.workshop import small_rim_drive as m


@pytest.fixture(scope="module")
def grid():
    plan, identity = m.identity(m.SEAL, simulate=False)
    old = m.previous()
    return plan, identity, old


def test_grid(grid):
    plan, _, old = grid
    jobs = list(m.keys(plan["drawings"]))
    assert len(old) == 32
    assert len(set(jobs)) == len(jobs) == 1216
    assert len({m.name(k) for k in jobs}) == 1216
    assert set(old) < set(jobs)
    assert all(m.active(k).span == 81.5 for k in old)
    assert all(k[1].startswith("963.") for k in old)
    assert all(
        sum(k[1] == uid for k in jobs) == (16 if uid.startswith("963.") else 32)
        for uid in plan["drawings"]
    )


def test_cannot_cross_assign(grid):
    _, _, old = grid
    key = ("5fs", "963.ring", "fixed", 1)
    records = old[key]
    changed = deepcopy(records)
    changed[0]["start"] = "moving_reverse"
    with pytest.raises(ValueError):
        m.group(key, changed)
    for bad in [
        ("5fs", "963.ring", "closer", 1),
        ("5fs", "963.ring", "fixed", -1),
        ("5fs", "963.ring", "fixed", True),
        ("5fs", "975.reference", "closer", 1),
        ("1.25fs", "963.ring", "fixed", 1),
    ]:
        with pytest.raises(ValueError):
            m.group(bad, records)
    with pytest.raises(ValueError, match="Incomplete"):
        m.group(key, records[:7])


def test_resume(grid, tmp_path, monkeypatch):
    plan, stamp, old = grid
    key = ("5fs", "963.reference", "fixed", 0)
    items = old[key]
    for phase in m.STAGES:
        (tmp_path / phase).mkdir()
    expected = sum(x["result"]["steps"] for x in items)
    assert m.visit(tmp_path, "measure", key, stamp, 1, old) == 0
    lookups = []
    original = m.group

    def play(k, saved=None):
        if saved is None:
            lookups.append(k)
            return deepcopy(items)
        return original(k, saved)

    monkeypatch.setattr(m, "group", play)
    # Simulate a new group so both processes must evaluate it before packing.
    for phase in m.STAGES:
        for _ in range(2):
            assert m.visit(tmp_path, phase, key, stamp, 1, {}) == expected
    assert lookups == [key, key]
    monkeypatch.setattr(m, "keys", lambda docs: iter([key]))
    small = dict(plan, launches=8, prior_launches=0)
    data = m.collect(tmp_path, small, stamp, {})
    digest = m.confirm(small, stamp, {}, data)
    assert digest["steps"] == expected and digest["repeated"] == 8
    with pytest.raises(ValueError):
        m.stored(tmp_path, "measure", dict(stamp, plan="other"), key)
    with pytest.raises(ValueError):
        m.collect(tmp_path, small, stamp, old)
    with pytest.raises(ValueError):
        m.read(tmp_path / "repeat" / m.name(key), 100)
    data[0]["key"][-1] = 2
    with pytest.raises(ValueError):
        m.confirm(small, stamp, {}, data)


def test_repeat_disagreement(grid, tmp_path):
    _, stamp, old = grid
    key = ("1.25fs", "963.ring", "fixed", 2)
    folder = tmp_path / "repeat"
    folder.mkdir()
    m.save(
        folder / m.name(key), dict(phase="repeat", run=stamp, key=key, records=old[key]), m.f.LIMIT
    )
    assert m.visit(tmp_path, "repeat", key, stamp, 1, old) > 0
    with pytest.raises(ValueError, match="replay"):
        m.visit(tmp_path, "repeat", key, stamp, 1, {key: old[("5fs", "963.ring", "fixed", 2)]})
