"""Check matched resampling, invalid cases, exact accounting and the engineering gate."""

import numpy as np
import pytest

from atompile import eight_results as q

e, d = q.e, q.d


def test_pair_resampling_stays_in_partition():
    picks = q.sample()
    assert np.array_equal(picks, q.sample())
    assert np.all(picks // 8 == np.arange(120)[None, :] // 8)
    assert np.all((picks >= 0) & (picks < 120))
    assert np.any(picks[0] != np.arange(120))
    # All members of a partition agree, so resampling keeps its exact mass.
    x = [dict(credit=i // 8) for i in range(120)]
    y = [dict(credit=3)] * 120
    out = q.distribution(x, y, picks)
    assert out["integer_limits"] == [480, 480] and out["credit"] == 480
    assert [out[k] for k in ("wins", "ties", "losses")] == [88, 8, 24]
    assert out["limits"] == [4 / 256_000_000] * 2
    # Check reported endpoints against an independent count of selected indices.
    counts = np.array([(row == 77).sum() for row in picks])
    a = [dict(credit=int(i == 77)) for i in range(120)]
    z = [dict(credit=0)] * 120
    ans = q.distribution(a, z, picks)
    assert ans["integer_limits"] == sorted(counts)[499:19501:19001]
    with pytest.raises(ValueError):
        q.distribution(a[:-1], z, picks)


def test_strict_positive_requirements():
    a = dict(credit=1, integer_limits=[1, 2])
    z = dict(credit=0, integer_limits=[0, 0])
    assert q.decision(a, a)
    assert not q.decision(a, z) and not q.decision(z, a)
    assert not q.decision(dict(credit=5, integer_limits=[0, 11]), a)


def test_nominations_use_coverage_first_then_joint_credit_then_order():
    words = list("bcaed") * 24
    items = {
        k: dict(credit=n, robust=m)
        for k, n, m in (("a", 80, 9), ("b", 80, 9), ("c", 82, 8), ("d", 79, 9), ("e", 100, 10))
    }
    best = q.nominate(words, items, {"e"})
    assert best["wheel"] == "a" and best["indices"] == list(range(2, 120, 5))
    assert best["candidates"] == 4
    assert q.nominate(words, items, set())["wheel"] == "e"
    assert q.nominate(words, items, set(words)) is None
    with pytest.raises(ValueError):
        q.nominate(words[:118], items, set())


def result(bits, factor):
    n = bits.bit_count()
    return q.score.Result(
        (bits,) * 5, np.array([[1_000_000, 700_000, factor]] * n, np.int64).reshape(n, 3), "a" * 64
    )


def test_shared_and_extra_launches_account_for_whole_difference():
    data = {
        "x": {k: result(7, 300) for k in q.f.PANELS["fine"]},
        "y": {k: result(12, 400) for k in q.f.PANELS["fine"]},
    }
    w = q.shared(["x"] * 119 + ["z"], ["y"] * 120, data, {"z"})
    assert (w["gain"], w["loss"], w["both"]) == (238, 121, 119)
    assert w["work_effect"] == -200 * 119 and w["coverage_effect"] == 2 * (238 * 300 - 121 * 400)
    assert w["work_effect"] + w["coverage_effect"] == 2 * (119 * 3 * 300 - 120 * 2 * 400)


def test_all_paths_and_reference():
    original = e.locked("09f32de2b39c577c28a35f71fc387b677452b10e1cfa6c6ccd46b43bf2ba6051")
    actions = {k: [["00"] * 120 for _ in range(8)] for k in e.PLAYERS}
    for k in ("league", "simultaneous"):
        actions[k][0] = ["33"] * 120
        actions[k][-1] = ["11"] * 120
    paths = e.paths(original, actions)
    answers = dict(frames=paths, actions=actions)
    target = paths["league"][-1][0]
    layout, rows = {}, {}
    for mode in q.f.PANELS:
        plan, gears = q.f.layout(mode, answers, original, {e.cycle(d.REFERENCE)}, {int(target, 4)})
        layout[mode] = plan
        rows[mode] = {
            w: {
                k: result(1 if w == d.REFERENCE else 3, 20 if w in original else 30)
                for k in q.f.PANELS[mode]
            }
            for w in gears
        }
    doc = q.grade(answers, original, layout, rows)
    league = doc["terminal"]["league"]
    denied = paths["league"][-1].count(target)
    assert league["invalid"] == denied and league["credit"] == (120 - denied) * 120
    assert league["teeth"] == sum(
        q.digits(x, w) for x, w in zip(original, paths["league"][-1], strict=True)
    )
    assert league["energy"]["5fs"]["uniform_u_eV"] == 60 * (120 - denied)
    assert doc["agreement"]["simultaneous"]["total"] == 960
    assert doc["contrasts"]["local"]["losses"] == denied
    assert doc["contrasts"]["simultaneous"]["ties"] == 120 and doc["success"]
    assert doc["coarse"]["constant"][-1]["historical"] == 120
    assert doc["terminal"]["constant"]["uniform"] == 120
    assert doc["nominations"]["local"]["wheel"] == d.REFERENCE
    assert doc["nominations"]["league"]["wheel"] != target
    assert doc["calls"]["coarse"]["positions"] == 7800
    assert len(d.encode(doc)) < d.LIMIT
    rows["coarse"].pop(d.REFERENCE)
    with pytest.raises(ValueError, match="Inconsistent"):
        q.grade(answers, original, layout, rows)


def test_strict_reversals_require_opposite_signs():
    def a(*xs):
        return [dict(credit=x) for x in xs]

    shifts = q.crossings(a(1, 1, 0, 1), a(0, 1, 1, 0), a(0, 0, 1, 1), a(1, 1, 0, 0))
    assert shifts["strict_reversals"] == 2 and shifts["changed"] == 3
    assert shifts["coarse_rows_fine_columns"] == [[0, 0, 1], [1, 0, 0], [1, 0, 1]]
