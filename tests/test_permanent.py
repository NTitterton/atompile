"""A permanent machine must be built before seeing any deployment result."""

import copy
from itertools import chain

import pytest

from atompile.fetch import digest
from nanollm.gears.tournament import save
from nanollm.rival import evaluation as ev
from nanollm.rival import game as g
from nanollm.workshop import permanent as p


def test_nomination_uses_only_committed_self_play_and_original_designs(monkeypatch):
    plan, builds, cases = p.first()
    assert len(cases) == 24
    assert len(builds) == 18
    assert plan["groups"]["first"] == plan["groups"]["trained"][:6]
    assert [builds[i] for i in plan["groups"]["original"]] == g.openings()
    assert builds[plan["groups"]["rule"][0]] == g.openings()[5]
    _, challenge = p.sources()
    all_cases = [p.draws(s, challenge) for s in (*p.SEARCH, "test", "challenge")]
    combined = list(chain.from_iterable(all_cases))
    assert len(combined) == len(set(combined)) == 288
    for s, n in (("refine", 24), ("endurance", 32)):
        assert p.draws(s, challenge) == all_cases[2][:n]
    monkeypatch.setattr(p, "TRAINED", p.CONFIG)
    with pytest.raises(ValueError, match="Changed input"):
        p.first()


def test_adjust_without_cut_or_clock_change():
    b = g.Build(0, 59, 81.6, -4.0, 3)
    m = p.grid(b)
    assert len(m) == 9 and m[0] == b
    assert all(v.clock == b.clock and v.driver == b.driver and v.follower == b.follower for v in m)
    assert [s.axial for s in m[:3]] == [-4.0, -4.92, -3.08]
    assert [s.span for s in m[::3]] == [81.6, 81.37, 81.83]
    assert len(p.grid(g.Build(0, 59, 79.0, -6.9, 1))) == 4
    with pytest.raises(ValueError, match="six-decimal"):
        p.grid(g.Build(0, 59, 81.6000001, 0.0, 0))


def aborted(*args):
    return dict(
        status="unseated",
        steps=0,
        reason="test",
        accurate=False,
        admissible=False,
        failed=["unseated"],
        utility=-1.0,
        credit=0.0,
    )


@pytest.fixture
def selected(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "launch", aborted)
    old = p.draws
    cfg = copy.deepcopy(g.settings())
    for stage in ev.STAGES:
        cfg[stage]["installations"] = 2
    first = p.sources()
    monkeypatch.setattr(p, "sources", lambda: first)
    monkeypatch.setattr(g, "settings", lambda: cfg)
    monkeypatch.setattr(p, "draws", lambda s, c: old(s, c)[:2])
    one = p.first()
    folder = p.directory(tmp_path, "nominate")
    ev.assess(folder, "validation", one, 1, stop=1)
    with pytest.raises(ValueError, match="Incomplete panel"):
        p.pick(tmp_path, one)
    ev.assess(folder, "validation", one, 1, offset=1)
    two = p.second(p.pick(tmp_path, one))
    ev.assess(p.directory(tmp_path, "adjust"), "validation", two, 1)
    book = p.selection(tmp_path)
    assert book["deployments"]["trained"] == book["deployments"]["first"] == first[0][0].program
    for label in p.CENTERS:
        assert book["deployments"][label + "_adjusted"] == book["deployments"][label]
    return book


def test_reject_postselection_and_incomplete_results(tmp_path, selected, monkeypatch):
    path = tmp_path / "choice.json"
    save(path, selected)
    with pytest.raises(ValueError, match="SHA-256"):
        p.locked(path, "1" * 64)
    doc = p.locked(path, digest(path))
    with pytest.raises(ValueError, match="fixed evaluation"):
        p.panel("adjust", doc)
    panel = p.panel("test", doc)
    with pytest.raises(ValueError, match="restricted"):
        p.pick(tmp_path, panel)
    root = p.directory(tmp_path, "test")
    ev.assess(root, "test", panel, 2, stop=1)
    with pytest.raises(ValueError, match="Incomplete panel"):
        ev.read(root, "test", panel)
    ev.assess(root, "test", panel, 1)
    assert len(ev.read(root, "test", panel)[0]) == 2

    for i in range(2):
        tampered = copy.deepcopy(selected)
        name = tmp_path / f"bad-{i}.json"
        if i:
            tampered["deployments"]["trained"] = g.openings()[2].program
        else:
            tampered["nominate"]["grade"]["trained"][1] = 0.5
        save(name, tampered)
        with pytest.raises(ValueError, match="winner|selection"):
            p.locked(name, digest(name))


def test_reject_overlap_and_nonfinite_candidate(monkeypatch):
    _, challenge = p.sources()
    with pytest.raises(ValueError, match="Repeated"):
        p.check_disjoint(g.panel("validation"))
    with pytest.raises(ValueError, match="Unknown stage"):
        p.draws("unexpected", challenge)
    with pytest.raises(ValueError, match="Empty"):
        p.experiment("test", {"none": []}, challenge, {})
    with pytest.raises(ValueError, match="outside"):
        g.Build(0, 59, float("nan"), 3.0, 0)


@pytest.mark.parametrize("mode", p.PANELS)
@pytest.mark.parametrize("verify", [False, True])
def test_cli_takes_one_panel_lock(tmp_path, monkeypatch, mode, verify):
    """Exercise the real lock paths without starting a simulation."""
    import runpy
    import sys

    from nanollm.rival import league

    folder = p.directory(tmp_path, mode) / mode
    if verify:
        folder.mkdir(parents=True)
    argv = ["scripts/workshop/permanent.py", mode, "--root", str(tmp_path), "--sha256", "a" * 64]
    monkeypatch.setattr(sys, "argv", argv + (["--verify"] if verify else []))
    monkeypatch.setattr(p, "locked", lambda *_: {})
    monkeypatch.setattr(p, "panel", lambda *_: ({"stage": mode}, [], [None]))

    class AtSimulationStart(Exception):
        pass

    def check_access():
        with pytest.raises(BlockingIOError), league.lock(folder, verify=False):
            pytest.fail("An independent writer could enter")
        if verify:
            with league.lock(folder, verify=True):
                pass
        else:
            with pytest.raises(BlockingIOError), league.lock(folder, verify=True):
                pytest.fail("An independent reader could enter")
        raise AtSimulationStart()

    monkeypatch.setattr(league, "identity", check_access)
    with pytest.raises(AtSimulationStart):
        runpy.run_path(argv[0], run_name="__main__")
    with league.lock(folder, verify=False):
        pass
