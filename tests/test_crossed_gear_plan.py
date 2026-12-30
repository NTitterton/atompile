"""Recover each interior first on its old teeth and then on both new programs."""

from copy import deepcopy

import pytest

from scripts.workshop import crossed_gears as g


def test_gear_ledger():
    if not g.f.parts.REFERENCE.is_file():
        pytest.skip("Need fixed reference")
    result = g.prepare()
    assert set(result.meshes) == set(g.score.SCHEDULE)
    plan = result.record
    fields = plan["fixtures"]
    assert fields["uniform"]["sha256"] != fields["indexed"]["sha256"]
    for fixture in fields.values():
        assert fixture["exterior"] == 4832
        assert len(fixture["contacts"]) == 8
        assert set(fixture["fields"]) == {"04", "15", "26", "37", "spread"}
        assert fixture["contacts"][0]["hub"] == 1587
        assert fixture["contacts"][0]["rim"] == 223
    for name, row in plan["profiles"].items():
        q = plan["drawings"][name]
        assert row["follower_atoms"] == len(result.meshes[name].follower.atoms)
        assert (row["body"], row["program"]) == g.score.SCHEDULE[name]
        assert q["mass_mDa"] == row["mass_mDa"] == g.score.MASSES[row["body"]]
        assert len(row["estimates"]) == 8
        if row["body"] == g.score.CONTROL:
            assert all(v["extrapolated"] for v in row["estimates"].values())
    reference = plan["drawings"]["search-296-indexed"]
    for key, value in (
        ("period", 1),
        ("mass_mDa", 125077509),
        ("word", "0" * 16),
        ("total_change_A", 0.051),
        ("follower", reference["follower"]),
        ("interior", "a"),
    ):
        d = deepcopy(plan["drawings"])
        d["free-92-indexed"][key] = value
        with pytest.raises(ValueError):
            g.score.check_geometry(d, reference)
    if g.PLAN.exists():
        assert g.encode(plan) == g.PLAN.read_bytes()


def test_wrong_deletions():
    if not g.f.parts.REFERENCE.is_file():
        pytest.skip("Need fixed reference")
    rule = g.read(g.RULE)
    source = g.read("reports/load-paths-plan.json")
    source["nominees"][rule["body"]["free-92"]]["removed"].pop()
    with pytest.raises(ValueError, match="removal list"):
        g.gears.recover(rule, source)
