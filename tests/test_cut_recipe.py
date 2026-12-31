"""A drawing needs no force measurements or fitted model."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from atompile import cut_recipe as m
from scripts.workshop import cut_recipe as builder


def test_compact_reference():
    recipe = m.load()
    assert recipe["sources"] == builder.PINS
    assert len(recipe["chains"]) == 20
    assert recipe["parent"] == "7a77ce8337bc6de38407b4ac342471da7bbc52b9d02190d4df4b3677feb149b0"
    jobs = json.loads(Path("reports/all-cuts-ranks.json").read_bytes())["jobs"]
    assert set(jobs) == set(recipe["references"])
    assert Counter(k.split("-")[0] for k in jobs) == m.sweep.COUNTS
    assert sum(v["nominated"] for v in jobs.values()) == 11
    assert not {"all-cuts", "sign-predictions", "eight-signs"} & set(recipe["sources"])


def test_reject_changed_recipe(tmp_path):
    raw = m.PLAN.read_bytes()
    for value in (raw[:-2] + b" \n", raw + b"\n", None, raw.decode()):
        with pytest.raises(ValueError):
            m.parse(value)
    link = tmp_path / "recipe"
    link.symlink_to(m.PLAN.resolve())
    with pytest.raises(ValueError):
        m.load(link)
    data = m.load()
    data["base"].pop()
    with pytest.raises(ValueError):
        m.library({}, {}, data)


@pytest.fixture(scope="module")
def lab():
    from nanollm.gears import parts

    if not parts.REFERENCE.exists():
        pytest.skip("Build the reference drawings")

    def row(p):
        return dict(
            atomic_numbers=p.atoms.numbers, positions_angstrom=p.atoms.xyz, bond_index=p.bonds
        )

    driver, body = builder.generator.p.c.stock()
    return m.library(row(driver), row(body.base), m.load())


def test_exact_rebuild(lab):
    assert lab.verify() == dict(drawings=207, follower_atoms=2_090_413)
    original = lab.follower(m.rule.START)
    assert original.mass_mDa + lab.driver.mass_mDa == 122_294_479
    ids = lab.removed("four-01-04-10-15")
    assert ids == sorted(set(ids)) and len(ids) == 1171 + 24
    for name, job in builder.source("all-cuts-ranks")["jobs"].items():
        assert m.rule.edge.stamp(lab.removed(name)) == job["carbon_sha256"]
    example = lab.follower("four-01-04-10-15")
    assert example.xyz.shape == (10095, 3) and example.bonds.shape == (14931, 2)
    assert example.mass_mDa + lab.driver.mass_mDa == 121_998_151
    assert not example.xyz.flags.writeable


def test_only_balance_screened_combinations(lab):
    for k in (
        "four-01-04-10",
        "unknown",
        "one-20",
        "four-15-10-04-01",
        "two-04-04",
        None,
        False,
        1,
        [],
    ):
        with pytest.raises(ValueError):
            lab.follower(k)
    case = "four-01-04-10-15"
    invalid = replace(lab, references={case: "0" * 64})
    with pytest.raises(ValueError):
        invalid.follower(case)
    repeat = replace(lab, chains=(lab.chains[1],) * 20)
    with pytest.raises(ValueError):
        repeat.follower(case)
