"""Full old search inventories and synthetic model responses on two real menus."""

from __future__ import annotations

from copy import deepcopy

import pytest

from nanollm.workshop import elastic_paths as p

m = p.m
s = p.seq


@pytest.fixture(scope="module")
def menus():
    plan = p.report("regrow-start")
    first = {a["carbon_sha256"]: plan["initial"][b] for b, a in plan["starts"].items()}

    def offer(body, seen, skip):
        key = body["carbon_sha256"]
        if len(seen) == 1:
            return first[key]
        return dict(carbon_sha256=key, available=0, rejections={}, spring_A2=300.0, options=[])

    def respond(turn, obs):
        assert turn == 1
        logits = {
            k: list(map(float, range(14 if k == "base" else 8 if k.endswith("-tester") else 6)))
            for k in m.policies.PLAYERS
        }
        return [dict(question=m.question(q), tokens=324, logits=logits) for q in obs]

    def measure(body, menu, letter):
        return dict(score_A2=300.0)

    skip = p.tape.r.Exclusions(frozenset(), frozenset())
    raw, receipt = p.tape.sim.play(plan, skip, respond, offer=offer, measure=measure)
    steps, queries, lineup = p.paths(raw, plan)
    assert len(lineup) == 30 and len(steps) == 60 and len(queries) == 2
    assert {k + "." + v: t.summary() for (k, v), t in lineup.items()} == receipt["paths"]
    return steps.to_pylist(), queries.to_pylist(), plan


def test_reconstruct(menus):
    before, scores, plan = menus
    archive, lineup = s.recovered(before, scores, plan)
    assert len(archive["batches"]) == 1
    for name, t in lineup.items():
        assert (
            t.body["carbon_sha256"]
            == archive["paths"][".".join(name)][0]["menu"]["options"][
                m.drawings.action(t.steps[0]["kept"])
            ]["carbon_sha256"]
        )
    assert s.candidate(before[0]) == before[0]["body_carbons"]
    assert s.candidate(before[0], "F") == before[1]["body_carbons"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("question", "x"),
        ("letters", "A"),
        ("kept", None),
        ("turn", True),
        ("after", "x"),
        ("prompt", ""),
    ],
)
def test_invalid_decision(menus, field, value):
    steps, scores, plan = deepcopy(menus)
    steps[0][field] = value
    with pytest.raises(ValueError):
        s.recovered(steps, scores, plan)


def test_invalid_scores(menus):
    steps, scores, plan = deepcopy(menus)
    with pytest.raises(ValueError):
        s.recovered(steps[:-1], scores, plan)
    with pytest.raises(ValueError):
        s.responses([*scores, *scores])
    scores[0]["scores"][0]["logits"][0] = 99.0
    with pytest.raises(ValueError):
        s.recovered(steps, scores, plan)


def test_material_swaps():
    table = p.evolution("swaps")
    assert len(table) == 144
    sample = table.slice(0, 24).to_pylist()
    assert sum(r["charged"] for r in sample) == 192
    assert len(list(s.swapped(sample))) == 24
    sample[1]["before"] = "b"
    with pytest.raises(ValueError):
        list(s.swapped(sample))


def test_lighter():
    table = p.evolution("thinning")
    assert len(table) == 3072
    sample = table.slice(0, 512).to_pylist()
    assert len(list(s.thin(sample))) == 512
    sample[0]["new"] = []
    with pytest.raises(ValueError):
        list(s.thin(sample))
