"""Exercise all trajectories with artificial solutions on the frozen openings."""

from copy import deepcopy

import pytest

from nanollm.workshop import regrow_sim as s

r, m = s.r, s.m


@pytest.fixture
def plan():
    return r.read(r.ROOT)


def answers(turn, obs):
    """A one-question policy with synthetic restricted scores."""
    assert turn == 1 and len(obs) == 2
    scores = {
        k: [float(i) for i in range(14 if k == "base" else 8 if k.endswith("-tester") else 6)]
        for k in m.policies.PLAYERS
    }
    # All learned and base decisions will point at F. The batch selects A.
    return [dict(question=m.question(q), tokens=320, logits=scores) for q in obs]


def first_only(plan):
    starts = {body["carbon_sha256"]: name for name, body in plan["starts"].items()}

    def offer(body, seen, skip):
        k = body["carbon_sha256"]
        if len(seen) == 1:
            return plan["initial"][starts[k]]
        return dict(available=0, options=[], rejections={}, spring_A2=300.0, carbon_sha256=k)

    def measure(body, menu, letter):
        return dict(score_A2=300.0)

    return dict(offer=offer, measure=measure)


def run(plan):
    return s.play(plan, r.Exclusions(frozenset(), frozenset()), answers, **first_only(plan))


def test_duplicate_calculations_charge_each_player(plan):
    log, summary = run(plan)
    assert len(log["queries"]) == 2 and len(log["batches"]) == 1
    assert len(summary["paths"]) == 30 and len(summary["finalists"]) == 5
    actual = summary["cost"]["computed"]
    charge = summary["cost"]["charged"]
    saved = summary["cost"]["saved"]
    assert actual == dict(parent_solves=9, candidate_solves=12, prompts=2, tokens=640)
    assert charge["candidate_solves"] == 40 and charge["unused"] == 1040
    assert charge["selections"] == 30 and charge["accepted"] == 30
    assert charge["prompts"] == 20 and charge["tokens"] == 6400
    assert charge["parent_solves"] == 60 and saved["parent_solves"] == 51
    assert saved["candidate_solves"] == 28 and saved["prompts"] == 18
    for name, x in summary["paths"].items():
        assert len(log["paths"][name]) == 2
        assert x["submissions"] == (
            {ch: 1 for ch in m.LETTERS}
            if name.endswith(".batch")
            else {log["paths"][name][0]["kept"]: 1}
        )


def test_scheduler_replays_without_model(plan):
    log, d = run(plan)
    other, summary = s.play(
        plan, r.Exclusions(frozenset(), frozenset()), s.saved(log), **first_only(plan)
    )
    assert r.c.encode(other) == r.c.encode(log) and d == summary
    assert len([p for p in log["paths"].values() if "tester" in p[0]["decision"]]) == 6
    for name, q in log["paths"].items():
        if name.endswith(".base"):
            assert q[0]["kept"] == "F"
        if name.endswith(".batch"):
            assert q[0]["kept"] == "A"


def test_only_clean_observations(plan):
    def players(turn, obs):
        for x in obs:
            assert set(x) == {"mass_Da", "score_milli", "options"}
        return answers(turn, obs)

    log, _ = s.play(plan, r.Exclusions(frozenset(), frozenset()), players, **first_only(plan))
    assert list(log["queries"]) == log["batches"][0]["questions"]

    def broken(turn, obs):
        return list(reversed(players(turn, obs)))

    with pytest.raises(ValueError, match="Wrong question"):
        s.play(plan, r.Exclusions(frozenset(), frozenset()), broken, **first_only(plan))


def test_reject_different_start(plan):
    alt = deepcopy(plan)
    alt["initial"][m.STARTS[0]]["available"] += 1
    with pytest.raises(ValueError, match="Opening"):
        s.play(alt, r.Exclusions(frozenset(), frozenset()), answers, **first_only(plan))


def test_one_parent_different_search_histories(plan):
    t = s.trials(plan)
    a = t[m.STARTS[0] + ".gain"]
    b = t[m.STARTS[0] + ".ridge"]
    assert a.key == b.key
    a.seen.add("b" * 64)
    assert a.key != b.key
    with pytest.raises(ValueError):
        s.finish(t, s.Cache())


def test_recover_offline(plan):
    from atompile import regrow_paths as tape

    log, summary = run(plan)
    record, obs = tape.choices(log, plan, r.Exclusions(frozenset(), frozenset()))
    assert record == summary and [m.question(x) for x in obs] == list(log["queries"])
    for k in m.STARTS:
        for name in m.ALL:
            path = list(tape.drawings(plan, log, k, name))
            assert len(path) == 3
            assert path[0] == plan["starts"][k]["body_carbons"]
            assert path[1] == path[2]
            assert r.c.stamp(path[-1]) == record["paths"][k + "." + name]["carbon_sha256"]


def test_trace_attacks(plan):
    from atompile import regrow_paths as tape

    archive, _ = run(plan)
    for variant in range(9):
        bad = deepcopy(archive)
        route = bad["paths"][m.STARTS[0] + ".base"]
        if variant == 0:
            route[0]["kept"] = None
        elif variant == 1:
            route.pop()
        elif variant == 2:
            route[0]["decision"]["letters"] = "A"
        elif variant == 3:
            route[0]["results"][0]["score_A2"] = 305.0
        elif variant == 4:
            bad["batches"][0]["questions"].reverse()
        elif variant == 5:
            bad["queries"]["other"] = {}
        elif variant == 6:
            bad["queries"].clear()
        elif variant == 7:
            route[1]["menu"]["carbon_sha256"] = "b" * 64
        else:
            bad["paths"].pop(m.STARTS[0] + ".batch")
        with pytest.raises(ValueError):
            tape.choices(bad, plan, r.Exclusions(frozenset(), frozenset()))


def test_after_a_miss_on_real_drawing(plan):
    k = m.STARTS[0]
    a = s.trials(plan)[k + ".first"]
    menu = plan["initial"][k]
    a.advance(menu, dict(letters="A"), [dict(error=m.ERRORS[0])])
    next_menu = r.offer(a.body, a.seen, r.exclusions())
    assert a.options(next_menu)
    assert next_menu["rejections"]["known drawing"] >= 1
    assert menu["options"][0]["carbon_sha256"] not in {
        x["carbon_sha256"] for x in next_menu["options"]
    }
    assert next_menu["spring_A2"] == menu["spring_A2"]
    assert next_menu["available"] == menu["available"]


def test_detect_solver_failure(plan, monkeypatch):
    k = m.STARTS[1]
    a = s.trials(plan)[k + ".net"]
    menu = plan["initial"][k]

    def failed(part):
        raise ValueError(m.ERRORS[0])

    monkeypatch.setattr(r.q.p.spring, "screen", failed)
    assert r.measure(a.body, menu, "C") == dict(error=m.ERRORS[0])
    bad = deepcopy(menu)
    bad["options"][2]["carbon_sha256"] = "b" * 64
    with pytest.raises(ValueError):
        r.measure(a.body, bad, "C")

    def unrelated(part):
        raise ValueError("Missing instrument")

    monkeypatch.setattr(r.q.p.spring, "screen", unrelated)
    with pytest.raises(ValueError, match="Missing instrument"):
        r.measure(a.body, menu, "C")


def test_end_of_allowance(plan):
    k = m.STARTS[0]
    t = s.trials(plan)[k + ".batch"]
    t.seen.update(f"{i:064x}" for i in range(30))
    assert t.remaining == 6
    t.advance(plan["initial"][k], dict(letters=m.LETTERS), [dict(error=m.ERRORS[1])] * 6)
    assert t.remaining == 0 and t.closed
    with pytest.raises(ValueError):
        t.options(plan["initial"][k])
