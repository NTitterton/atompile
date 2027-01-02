"""Check circular indexing, weighted contributions and the identity of starts."""

import random
from itertools import permutations
from math import factorial

import pytest

from atompile import restore_symmetry as r
from atompile.fetch import digest


def score(mask, n):
    return dict(robust=mask.bit_count(), credit=n, mask=f"{mask:032x}", score=n / r.UNIT)


def test_registered_members():
    cfg = r.settings()
    groups = r.arms(cfg)
    w = groups["league"]["wheels"]
    assert groups["league"]["sites"] == [0, 2, 4, 11, 13, 15]
    assert w[0] == r.REF and w[1] == "1" + "0" * 15 and w[32] == "0" * 15 + "1"
    assert w[9] == groups["learned"]["final"]
    assert groups["search"]["wheels"][2] == "0000000003000000"
    assert len(set(w)) == 64
    assert len(set().union(*(g["wheels"] for g in groups.values()))) == 69


@pytest.mark.parametrize("word", ["0" * 16, "1" * 16, None, "22", "0" * 15 + "4"])
def test_invalid(word):
    with pytest.raises(ValueError):
        r.family(word)


def test_do_not_credit_substituted_starts():
    group = r.family("12" + "0" * 14)
    w = group["wheels"]
    x = dict(zip(w, [score(4, 110), score(3, 104), score(6, 108), score(3, 100)], strict=True))
    out = r.explain(group, x)
    assert out["matched"] == [w[1]] and out["chosen"] == w[1]
    assert out["count_only"] == [w[2], w[1]] and out["best"] == w[2]
    assert out["sites"][0]["removal"] == dict(gain=1, loss=1, robust=0, credit=8)
    assert out["nonadditive"] == dict(robust=-1, credit=-2)


def test_strict_subset_includes_empty_and_stable_ties():
    group = r.family("03001" + "0" * 11)
    w = group["wheels"]
    a = r.explain(group, {x: score(9, 30) for x in w})
    assert a["matched"] == [w[0], w[2], w[1]] and a["best"] == r.REF
    assert a["chosen"] == r.REF and w[3] not in a["count_only"]
    assert a["paths"]["matched"] == dict(count=2, example=[1, 4])
    assert a["paths"]["counts"] == a["paths"]["matched"]


def test_path_requirements():
    group = r.family("11" + "0" * 14)
    x = dict(
        zip(group["wheels"], [score(1, 1), score(2, 3), score(1, 2), score(3, 4)], strict=True)
    )
    a = r.explain(group, x)
    assert a["paths"]["matched"] == dict(count=1, example=[1, 0])
    assert a["paths"]["counts"] == dict(count=2, example=[0, 1])
    assert a["chosen"] is None and a["count_only"] == []


def test_compare_with_all_720_permutations():
    arm = r.family("3001200001100010")
    words = arm["wheels"]
    rng = random.Random(11342)
    table = {w: score(rng.randrange(1, 2**128), rng.randrange(1_000_000)) for w in words}
    a = r.explain(arm, table)
    assert a["paths"]["orders"] == 720
    for metric in ["credit", "robust"]:
        sums = [0] * 6
        for order in permutations(range(6)):
            previous = 0
            for j in order:
                mask = previous + 2**j
                sums[j] += table[words[mask]][metric] - table[words[previous]][metric]
                previous = mask
        assert [v["sums"][metric] for v in a["sites"]] == sums
        assert sum(sums) == factorial(6) * a["overall"][metric]


@pytest.mark.parametrize(
    "k,v", [("robust", True), ("credit", 1.25), ("mask", "1" * 32), ("score", 0), ("score", 1.0)]
)
def test_impossible_start(k, v):
    with pytest.raises(ValueError):
        r.check_score({**score(1, 100), k: v})


def test_changed_history():
    cfg = r.settings()
    groups = r.arms(cfg)
    plan, old = r.history()
    assert r.d.stamp(old) == "120ba819bae2c3c6805366e26375db6d97802f1f76705fd1efff63d49f382784"
    assert plan["counts"]["fresh"] == 40 and len(plan["queue"]) == 42
    left = {k: old[k] for k in old if "survey" in plan["sources"][k]}
    right = {k: old[k] for k in old if "rims" in plan["sources"][k]}
    assert len(left) == 27 and len(right) == 8 and len(set(left) & set(right)) == 6
    r.inventory(cfg, groups, left, right)
    right[r.REF] = {}
    with pytest.raises(ValueError, match="Different measured"):
        r.inventory(cfg, groups, left, right)
    if r.PLAN.exists():
        assert digest(r.PLAN) == r.d.stamp(plan)


def test_published():
    if not r.RESULT.exists():
        pytest.skip("Awaiting new combinations")
    report = r.replay(digest(r.RESULT))
    d = report["results"]
    assert d["measured"] == d["repeated"] == 53760
    assert d["totals"]["launches"] == 88320
    assert d["groups"]["league"]["overall"]["robust"] == 2
    assert len(d["scores"]) == 69
