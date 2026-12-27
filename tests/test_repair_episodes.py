"""Restore just the machines and bind the shared prefix to the new receipt chain."""

import json
from pathlib import Path

import pytest

from atompile.fetch import digest
from nanollm.rival import game
from nanollm.workshop import contest, episodes


def test_reset_does_not_rewind_time():
    builds = episodes.first_builds()
    assert len(builds) == 12 and builds == game.openings() * 2
    replacements = [builds[0]] * 12
    for i in range(24):
        assert episodes.starting(i, replacements) == (replacements if i % 2 else builds)
    assert episodes.settings()["training"]["new_launches"] == 5280
    with pytest.raises(ValueError):
        episodes.starting(24, builds)
    with pytest.raises(ValueError):
        episodes.starting(0, builds[:6])


def test_the_original_chain_is_unchanged_up_to_the_fork():
    ref = episodes.original()
    branch = episodes.recipe(ref)
    anchor = ref["rounds"][1]["seal"]
    assert branch["previous"] == anchor
    for i in (0, 1, 3, 4, 23):
        assert episodes.previous(i, "abcd", branch) == "abcd"
    with pytest.raises(ValueError, match="unchanged"):
        episodes.previous(2, "abcd", branch)
    expanded = episodes.previous(2, anchor, branch)
    assert expanded != anchor
    assert episodes.previous(2, anchor, dict(branch, source="other")) != expanded


def test_copy_isolated_from_live_policy(tmp_path, monkeypatch):
    source, target = tmp_path / "before", tmp_path / "after"
    source.mkdir()
    target.mkdir()
    original = {"recipe": "mock revision"}
    monkeypatch.setattr(contest, "recipe", lambda _: original)
    from nanollm.gears.tournament import save

    save(source / "origin.json", original)
    rounds = []
    for i in range(2):
        p = source / f"round-{i:03}"
        p.mkdir()
        for f in contest.FILES:
            (p / f).write_bytes(b"training state")
        (p / "ignored.txt").write_text("Unrelated file")
        save(p / "commit.json", dict(sequence=i))
        rounds.append(dict(seal=digest(p / "commit.json")))
    ref = dict(rounds=rounds, recipe=digest(source / "origin.json"))
    with pytest.raises(ValueError, match="independent"):
        episodes.initialize(source, source, ref, Path("."))
    for _ in range(2):
        episodes.initialize(source, target, ref, Path("."))
    assert json.loads((target / "branch.json").read_text()) == episodes.recipe(ref)
    for stage in ("round-000", "round-001"):
        assert {x.name for x in (target / stage).iterdir()} == {*contest.FILES, "commit.json"}
    step = "round-001/optimizer.safetensors"
    (target / step).write_bytes(b"new state")
    assert (source / step).read_bytes() == b"training state"
