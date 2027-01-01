"""Check the 160 group files per new drawing and resumption safeguards."""

from pathlib import Path

import pytest

from nanollm.workshop import brake_finals as q


def test_inventory(tmp_path):
    root = tmp_path / "runs"
    jobs = q.g.keys(["0" * 15 + "1"])
    phase = q.PHASES[0]
    paths = [q.destination(root, phase, k) for k in jobs]
    assert len(set(paths)) == 160
    assert sum(x.parent.parent.name == "nominal" for x in paths) == 32
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    q.inventory(root, phase, jobs)
    (root / "outside" / phase / "extra").touch()
    with pytest.raises(ValueError):
        q.inventory(root, phase, jobs)


def test_link_guards(tmp_path):
    k = q.g.keys(["0" * 15 + "2"])[0]
    root = tmp_path / "run"
    root.symlink_to(tmp_path)
    with pytest.raises(ValueError):
        q.destination(root, q.PHASES[0], k)
    real = tmp_path / "plain"
    (real / "outside").mkdir(parents=True)
    (real / "outside" / q.PHASES[0]).symlink_to(tmp_path)
    with pytest.raises(ValueError):
        q.destination(real, q.PHASES[0], k)


def test_worker_limit_and_protocol():
    for workers in (0, 13, True, 0.25):
        with pytest.raises(ValueError):
            q.run("measure", "1" * 64, Path("unused"), workers, 10)
    with pytest.raises(ValueError):
        q.destination(Path("unused"), "verify", ("5fs", 0, "1" * 16, 9))
    assert list(q.PHASES) == ["measure", "repeat"]


def test_both_contact_implementations_are_checked(monkeypatch):
    calls = []
    monkeypatch.setattr(q.m, "group", lambda key, data: calls.append(("motion", key)))
    monkeypatch.setattr(q.sweep, "group", lambda key, data: calls.append(("loads", key)))
    jobs = q.g.keys(["0" * 15 + "1"])
    q.validate_groups([dict(key=list(k), records=[]) for k in jobs])
    assert [key for mode, key in calls if mode == "motion"] == [
        list(k[:3]) for k in jobs if k[3] == 2
    ]
    assert [key for mode, key in calls if mode == "loads"] == list(map(list, jobs))
