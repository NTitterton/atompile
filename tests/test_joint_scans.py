"""A new edit shortlist must depend only on earlier model ranks and pinned CAD."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.gears import joint, parts, surface


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import joint_scans

    return joint_scans


def test_tally_and_control_library():
    data = json.loads(joint.MENU.read_bytes())
    assert joint.book(data["votes"][::-1])["programs"] == data["programs"]
    assert len({r["id"] for r in data["votes"]}) == 24
    assert data["tally"][0] == dict(cuts=[0, 0], votes=48, points=384)
    assert data["tally"][1] == dict(cuts=[0, 59], votes=44, points=253)
    cuts = joint.catalog()
    assert len(set(cuts)) == 15
    for a, b in zip(cuts[1:8], cuts[8:], strict=True):
        assert (a[0] == 0) == (b[0] == 0)
        assert (a[1] == 0) == (b[1] == 0)
    votes = deepcopy(data["votes"])
    votes[2]["picks"][1] = [0, 0]
    with pytest.raises(ValueError, match="ranking"):
        joint.choose(votes)
    with pytest.raises(ValueError, match="Missing"):
        joint.choose(votes[3:])


def test_grid_keeps_cuts_and_original_mountings():
    intact = joint.pair((0, 0))
    edited = joint.pair((0, 59))
    grid = joint.scan((0, 59), 3)
    assert joint.shape(grid) == (25, 13, 192, 49, 8)
    assert grid.mesh.driver.atoms is intact.driver.atoms
    assert grid.mesh.follower.atoms is edited.follower.atoms
    assert len(intact.follower.atoms) - len(edited.follower.atoms) == 608
    assert grid.mesh.follower.inertia == edited.follower.inertia != intact.follower.inertia
    assert grid.mesh.key == "S8-H16"
    assert np.array_equal(grid.span, surface.Grid(intact, 3).span)
    bad = [(False, 0), (1,), (-1, 0), (0, 999), None, (0, 0, 1)]
    for choice in bad:
        with pytest.raises(ValueError, match="tooth edits"):
            joint.pair(choice)
    with pytest.raises(ValueError, match="index"):
        joint.scan((0, 0), 2)


def test_grid_contacts_follow_the_modified_atoms():
    if not parts.LIBRARY.exists():
        pytest.skip("Build the contact kernel to test forces")
    fields = []
    for c in ((0, 0), (0, 59)):
        g = joint.scan(c, 1)
        m = joint.pair(c)
        poses = m.poses(np.arange(4) / 3, np.array([0.8, 0.9, 1.0, 1.04]), 80.35, -5.0)
        a = g.mesh.contacts(poses)
        np.testing.assert_array_equal(a, m.contacts(poses))
        fields.append(a)
    assert np.max(abs(fields[1] - fields[0])) > 1e-6


def test_slabs_are_bound_to_their_locations(script, monkeypatch, tmp_path):
    tasks = script.tasks()
    assert len(tasks) == len(set(map(script.basename, tasks))) == 1125
    assert int(np.prod(script.SLAB[:-1]) * len(tasks)) == 137592000
    shape = (1, 5, 3, 8)
    monkeypatch.setattr(script, "SLAB", shape)
    monkeypatch.setattr(script, "measure", lambda *_: np.ones(shape, "<f4"))
    key = (3, 1, 14)

    def run(context, create):
        return script.slab(tmp_path, key, None, context, create)

    # The real scan needs 12 GB free. This miniature slab only writes 480 data bytes.
    capacity = SimpleNamespace(free=11_999_999_999)
    monkeypatch.setattr(script, "shutil", SimpleNamespace(disk_usage=lambda _: capacity))
    with pytest.raises(OSError, match="12 GB"):
        run("source", True)
    assert not list(tmp_path.iterdir())
    capacity.free = 12_000_000_000
    original = run("source", True)
    assert run("source", False) == original
    with pytest.raises(ValueError, match="misfiled"):
        run("changed", True)
    p = next(tmp_path.glob("*.npy"))
    data = p.read_bytes()
    p.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="misfiled"):
        run("source", False)
    for bad in (np.zeros(shape), np.full(shape, np.inf, "<f4"), np.full(shape, -1, "<f4")):
        with pytest.raises(ValueError, match="invalid"):
            script.check(bad)


def test_multiple_processes_can_share_the_ordered_queue(script, tmp_path):
    rec = script.rec
    order = [("job", i) for i in range(6)]
    seen = set()

    def trial(item, create):
        if create:
            seen.add(item)
        assert item in seen
        return item

    with rec.lock(tmp_path / "locks" / "000002"):
        assert rec.collect(tmp_path, {"plan": 1}, order, trial, 2) is None
        assert set(order) - seen == {order[2]}
    rec.collect(tmp_path, {"plan": 1}, order, trial, 2)
    assert rec.collect(tmp_path, {"plan": 1}, order, trial, 0) == order
    with pytest.raises(ValueError, match="Mismatched"):
        rec.collect(tmp_path, {"plan": 2}, order, trial, 1)
