"""Shared random numbers, equal budgets and immutable search controls."""

import copy
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from nanollm.rival import game, league, program
from nanollm.workshop import control_panels as panels
from nanollm.workshop import designer_control as search


def test_untrained_controls_use_identical_mounting_draws():
    parents = game.openings() * 2
    faults = list(range(6)) * 2
    for step in (0, 3, 23):
        choices = []
        for arm in ("local", "known"):
            sample = search.mutation(arm, step, parents, faults)
            commands = search.experience.action_check(dict(sample, lengths=[750] * 48), step)
            assert len(commands) == 48
            assert [c.fault for c in commands] == [f for f in faults for _ in range(4)]
            choices.append(commands)
        left, right = choices
        assert [c.values[3:] for c in left] == [c.values[3:] for c in right]
        assert all((c.driver, c.follower) == (0, 59) for c in right)
        assert any((c.driver, c.follower) != (0, 59) for c in left)
    with pytest.raises(ValueError, match="language"):
        search.mutation("frozen", 0, parents, faults)


def test_shared_step_requires_a_committed_proposal(tmp_path):
    (tmp_path / "round-000").mkdir()
    (tmp_path / "round-000" / "commit.json").write_text("{}")
    with pytest.raises(ValueError, match="shared"):
        search.shared(tmp_path, [], None, None)
    cfg = search.settings()["search"]
    assert cfg["new_launches"] == 3 * cfg["launches"] - 240 == 17040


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


def fake_context(codec, prompts):
    return None, torch.full((len(prompts),), 200, dtype=torch.long)


@pytest.mark.parametrize("arm", ["known", "local"])
def test_restart_or_tamper(tmp_path, monkeypatch, arm):
    monkeypatch.setattr(game, "launch", aborted)
    monkeypatch.setattr(search.generate, "context", fake_context)
    monkeypatch.setattr(program, "describe", lambda b, s, r: str(b))
    with ThreadPoolExecutor(2) as pool:
        search.run(arm, tmp_path, pool=pool, limit=1, codec=object(), reserve=1)
        search.run(arm, tmp_path, pool=pool, limit=2, codec=object(), reserve=1)
    assert search.run(arm, tmp_path, limit=2) is None
    file = tmp_path / arm / "round-001" / "proposal.json.gz"
    raw = league.restore(file)
    file.unlink()
    league.store(file, dict(raw, codes=raw["codes"][::-1]))
    with pytest.raises(ValueError, match="Changed round evidence"):
        search.run(arm, tmp_path, limit=2)
    with pytest.raises(ValueError, match="Invalid arm"):
        search.run(arm, tmp_path, limit=25)


def test_frozen_arm_refuses_a_different_adapter(tmp_path):
    adapter = tmp_path / "other.safetensors"
    adapter.write_bytes(b"test")
    with pytest.raises(ValueError, match="initial adapter"):
        search.run("frozen", tmp_path, anchor=adapter, limit=1)


def test_new_panels_and_shared_duties():
    assert set(panels.conditions("validation")).isdisjoint(panels.conditions("test"))
    assert len(panels.conditions("test")) == 192
    for name, n in (("refine", 24), ("endurance", 32)):
        assert panels.conditions(name) == panels.conditions("test")[:n]


def test_duplicate_hardware_and_selection_on_complete_validation():
    first, second = game.openings()[:2]
    options = dict(online=[first, second, first], frozen=[second, first])
    spec = panels.design("validation", options, {})
    assert spec[1] == [first, second]
    records = [[[aborted() for _ in range(4)] for _ in spec[1]] for _ in spec[2]]
    stamp = {"experiment": spec[0], "inputs": "test"}
    selected = panels.select(spec, records, stamp)
    assert selected["winners"] == {"online": first.program, "frozen": second.program}
    assert selected["physical_launches"] == 192
    with pytest.raises(ValueError, match="full validation"):
        panels.select(spec, records[:-1], stamp)
    bad = copy.deepcopy(stamp)
    bad["experiment"]["stage"] = "test"
    with pytest.raises(ValueError, match="full validation"):
        panels.select(spec, records, bad)
