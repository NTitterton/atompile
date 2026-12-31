"""Exercise offset invariance, the one-start cap and a paired blind submission."""

import numpy as np
import pytest

from atompile import repair_centering as c
from atompile import repair_diagnostic as d


def test_relative_logits():
    prior = np.zeros((3, 48), dtype=np.int64)
    prior[:, 0] = c.SCALE // 4
    prior[1, 0] = 2 * c.SCALE
    x = np.zeros((3, 48), dtype=np.float32)
    x[:2, 1] = 4.0
    x[2, :] = 9
    x += 7
    weights = {seed: x for seed in c.m.SEEDS}
    d = c.choose(prior, weights)
    assert d["original"]["actions"] == [0, 0, 0]
    assert d["centered"]["actions"] == [1, 0, 0]
    assert d["switches"] == 1
    a, b = c.correction(x, prior, True)
    other, info = c.correction(x - 15, prior, True)
    assert b["width"] == pytest.approx(info["width"])
    np.testing.assert_allclose(a, other, atol=1e-13)
    assert c.menu(prior)[1].sum() == 1
    prior[1, 0] = c.SCALE
    assert c.menu(prior).all()
    with pytest.raises(ValueError):
        c.choose(prior, {})
    for y in (x.astype(float), x[:, :47], np.full_like(x, np.inf)):
        with pytest.raises(ValueError):
            c.correction(y, prior, True)


def test_recover_original():
    rng = np.random.default_rng(202617)
    words = ["3210" * 4, "0123" * 4, "1111" * 4]
    n = len(words)
    values = {
        k: rng.normal(size=(n, c.m.old.raw.width(k.partition("-")[2] or k))).astype(np.float32)
        for k in c.m.RAW
    }
    prior = rng.integers(-3 * c.SCALE, 3 * c.SCALE, size=(n, 48))
    target, _ = c.m.decode(words, values, prior)
    ix = c.m.legal(words)
    for role in c.m.ARMS:
        training = {}
        for seed in c.m.SEEDS:
            delta = values["corrected-" + c.m.a.label(seed, role)] - values["base"][:, :64]
            training[seed] = np.take_along_axis(delta, ix, 1)
        assert (
            c.choose(prior, training)["original"]["actions"]
            == target["actions"]["corrected-" + role]
        )


def test_optimistic_ceiling():
    n = 6
    row = c.game.screen.Outcome
    a, b, d, e = [row(i, 0, "0" * 64) for i in [1, 3, 6, 7]]
    starts = [[a], [a], [b], [b], [d], [e]]
    movements = [[q, b, e, *([d] * 45)] for q in (a, a, a, b, a, d)]
    allowed = np.zeros((n, 48), dtype=bool)
    allowed[:, :2] = True
    plan = dict(
        rules=c.PIN,
        rule=[0] * n,
        cases={
            k: {
                r: dict(centered=dict(actions=[1] * n), original=dict(actions=[0] * n))
                for r in c.m.ARMS
            }
            for k in c.m.CASES
        },
    )
    result = c.evaluate(plan, allowed, starts, movements)
    sums = result["methods"]
    assert sums["best"]["gain"] == 7
    assert sums["available"]["gain"] == sums["observed-league-centered"]["gain"] == 2
    assert sums["neighbors"]["gain"] == 0
    assert result["comparisons"]["league"]["original"]["fallback"]["total"] == 2
    allowed[0, 1] = False
    with pytest.raises(ValueError):
        c.evaluate(plan, allowed, starts, movements)


def test_saved_diagnostic():
    c.settings()
    if not c.PLAN.exists():
        pytest.skip("Waiting for the secondary submission")
    plan, allowed = c.submission()
    assert plan["rule"] == c.grade.submission(plan["picks"])[2]["picks"]["controls"]["neighbors"]
    assert plan["candidates"] == int(allowed.sum())
    assert c.grade.encode(plan) == c.PLAN.read_bytes()


def test_saved_result():
    if not c.OUT.exists():
        pytest.skip("Awaiting the paired results")
    result = d.score(c.digest(c.PLAN), c.digest(c.grade.OUT))
    assert c.grade.encode(result) == c.OUT.read_bytes()
    values = result["methods"]
    assert values["neighbors"]["gain"] <= values["available"]["gain"] <= values["best"]["gain"]


def test_tied_edits_and_signed_ceiling():
    # Equal zero gain after fallback hides a worse signed edit. A positive
    # tie can recover the same count with different conditions or reserves.
    def row(mask, reserve=0):
        return c.game.screen.Outcome(mask, reserve, "0" * 64)

    starts = [[row(3)], [row(1)]]
    options = [[row(0), row(3), *([row(1)] * 46)], [row(3), row(5, 5), *([row(0)] * 46)]]
    totals, ties = d.hindsight(starts, options)
    assert ties["different_actions"] == 2
    assert ties["different_signed_gains"] == 1
    assert ties["first_maximum"]["gain"] == totals["gain"] == 1
    assert ties["first_maximum"]["raw"] == -1 and totals["raw"] == 1
    assert totals["accepted_by_type"] != ties["first_maximum"]["accepted_by_type"]
    with pytest.raises(ValueError):
        d.hindsight(starts, [options[0][:-1], options[1]])
