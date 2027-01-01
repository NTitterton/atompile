"""Every balanced chain set has exactly one force record, bound to its geometry."""

import json
from collections import Counter
from copy import deepcopy

import pytest

from scripts.workshop import gallery_cut_results as g


@pytest.fixture(scope="module")
def sources():
    return (
        g.old.material(g.old.OUTPUT, g.old.PREFIX),
        json.loads(g.RANKS.read_bytes()),
        json.loads(g.FORCES.read_bytes()),
    )


def test_earlier_gallery_stays_fixed(sources):
    data, ranks, trials = sources
    assert g.old.digest(g.old.OUTPUT) == g.PINS[str(g.old.OUTPUT)]
    assert len(data["tests"]) == 11
    output, note = g.build()
    assert output == g.OUTPUT.read_bytes() and note == g.PROOF.read_bytes()
    payload = g.old.material(g.OUTPUT, g.PREFIX)
    assert payload == g.connect(data, ranks, trials)
    assert set(payload["fresh"]) == set(trials["new"]) and len(trials["new"]) == 196
    assert not set(payload["fresh"]) & set(data["tests"])
    assert len(output) < 900_000 and b"<" not in output
    receipt = json.loads(note)
    assert receipt["sha256"] == g.old.digest(g.OUTPUT)
    assert receipt["measurements"] == 1656 and receipt["rankings"] == 16
    assert receipt["sources"] == payload["sources"] == g.PINS


def test_all_signs_and_four_orderings(sources):
    old, ranks, outcome = sources
    page = g.old.material(g.OUTPUT, g.PREFIX)
    tests = {**old["tests"], **{k: v["test"] for k, v in page["fresh"].items()}}
    assert set(tests) == set(ranks["jobs"])
    assert len(tests) == 207 and sum(x["successes"] for x in tests.values()) == 1129
    for name, test in tests.items():
        record = outcome["results"][name]
        assert test["successes"] == record["successes"]
        assert len(test["cases"]) == 8
        for sign, obs in test["cases"].items():
            trial = record["directions"][sign]
            assert all(trial[k] == v for k, v in obs.items())
            assert obs["passed"] == (
                obs["valid"] and obs["returns"] and 20 <= obs["along_mdeg"] <= 40
            )
    for key, total in g.COUNT.items():
        group = page["groups"][key]
        names = {k for k in tests if k.split("-")[0] == key}
        assert (
            len(names) == total and group["mass"] == outcome["decision"]["groups"][key]["mass_mDa"]
        )
        assert tuple(sorted(group["orders"])) == tuple(sorted(g.PLAYERS))
        for player, order in group["orders"].items():
            assert set(order) == names and len(order) == total
            assert order == ranks["ranks"][key][player]["order"]
        counts = Counter(tests[k]["successes"] for k in names)
        assert group["counts"] == [counts[i] for i in range(9)]
    assert tests["one-02"]["successes"] == 8
    assert tests["three-03-13-15"]["zero"] == "unresolved"
    assert all(not s["valid"] for s in tests["three-03-13-15"]["cases"].values())
    assert tests["four-04-07-14-15"]["cases"]["26+"]["status"] == "stopped"


@pytest.mark.parametrize(
    "case",
    [
        "identity",
        "missing",
        "mass",
        "estimate",
        "fallback",
        "nomination",
        "passed",
        "ranking",
        "history",
        "old",
    ],
)
def test_catch_changed_panel(sources, case):
    base, order, report = deepcopy(sources)
    t = report["results"]["one-02"]
    job = order["jobs"]["one-02"]
    if case == "identity":
        job["carbon_sha256"] = order["jobs"]["one-03"]["carbon_sha256"]
    elif case == "missing":
        report["new"].pop()
    elif case == "mass":
        t["mass_mDa"] += 1
    elif case == "estimate":
        t["directions"]["15+"]["estimate_mdeg"] += 0.00001
    elif case == "fallback":
        t["fallback"] = True
    elif case == "nomination":
        job["nominated"] = True
    elif case == "passed":
        t["directions"]["26+"]["along_mdeg"] = 40.001
    elif case == "ranking":
        report["decision"]["groups"]["one"]["histogram"][-1] = 0
    elif case == "history":
        report["repeated"] -= 1
    elif case == "old":
        base["tests"]["one-15"]["successes"] = 8
    with pytest.raises(ValueError):
        g.connect(base, order, report)
