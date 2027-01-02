"""Guard joint work, start identities, within-pair draws and the strict decision rule."""

import hashlib

import numpy as np
import pytest

from atompile import reward_results as g
from atompile.fetch import digest

d, r = g.d, g.r


def prompts():
    original = r.p.design(r.settings()["sources"][str(d.PLAN)])["test"]
    return sorted(original, key=d.holes)


def entry(cases):
    mask = sum(1 << i for i in cases)
    data = np.array([[1_000_000, v, v] for _, v in sorted(cases.items())], np.int64).reshape(-1, 3)
    return r.score.Result((r.score.ALL,) * 4 + (mask,), data, "a" * 64).pack()


def test_robust_work():
    a = entry({2: 7, 3: 10, 6: 8, 127: 0})
    b = entry({0: 77, 2: 2, 6: 8, 127: 0})
    flags, credit = g.observed({"5fs": a, "1.25fs": b})
    assert flags.nonzero()[0].tolist() == [2, 6, 127]
    assert credit.sum() == 25 and credit[2] == 9 and credit[6] == 16
    with pytest.raises(ValueError):
        g.observed({"5fs": a})


def test_paired_decomposition():
    a = np.zeros((3, 128), np.int64)
    b = a.copy()
    a[0, :4] = [8, 7, 0, 4]
    b[0, :4] = [0, 3, 5, 2]
    b[1, 2] = 12
    a[2, 12] = b[2, 12] = 1
    same = np.array([False, False, True])

    def run():
        return g.compare((a > 0, a), (b > 0, b), same)

    v, diff = run()
    assert diff.tolist() == [9, -12, 0]
    assert v["shared"] == 3 and v["gained"] == 1 and v["lost"] == 2 and v["neither"] == 378
    assert v["gain_credit"] == 8 and v["loss_credit"] == 17 and v["shared_change"] == 6
    assert v["win"] == v["loss"] == v["tie"] == v["identical"] == 1
    assert v["mean"] == -1 / g.CREDIT
    same[0] = True
    with pytest.raises(ValueError):
        run()
    same[0] = False
    a[0, 0] = 2_000_001
    with pytest.raises(ValueError):
        run()


def test_one_based_limits():
    questions = prompts()
    weights = np.arange(480, dtype=np.int64) ** 2 - 70000
    delta = {key: weights.copy() for key in g.OTHERS}
    delta["zero"][:] = 0
    delta["fine_fixed"] = -weights
    ticket = g.sensitivity(questions, delta)
    assert ticket["seed"] == 270102103 and ticket["draws"] == 20000
    rng = np.random.default_rng(270102103)
    chunks = []
    for _ in range(20):
        draw = rng.integers(4, size=(1000, 480))
        chosen = draw + 4 * (np.arange(480) // 4)
        chunks.extend(weights[chosen].sum(axis=1).tolist())
    totals = sorted(chunks)
    check = ticket["bands"][g.CONTROL]
    assert check["sha256"] == hashlib.sha256(np.asarray(chunks, dtype="<i8").tobytes()).hexdigest()
    assert check["limits"] == [totals[499], totals[19500]]
    assert ticket["bands"]["fine_fixed"]["limits"] == [-totals[19500], -totals[499]]
    assert ticket["bands"]["zero"]["zero"] == 20000
    assert ticket["bands"]["zero"]["interval"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        g.sensitivity(questions[::-1], delta)
    with pytest.raises(ValueError):
        g.sensitivity(questions, {**delta, "zero": weights.astype(float)})


@pytest.mark.parametrize(
    "mean,lower,out", [(1, 1, True), (0, 1, False), (1, 0, False), (-1, 0, False), (9, -1, False)]
)
def test_strict_rule(mean, lower, out):
    assert g.passed(mean, lower) is out


def test_all_policies_shared_drawings():
    questions = prompts()
    actions = {k: ["00"] * 480 for k in r.METHODS}
    actions[g.PRIMARY][0] = "01"
    ledger = g.ballot.measurement(questions, actions)
    assert ledger["unique"] == 481
    rows = {w: {s: entry({0: 2}) for s in r.STEPS} for w in ledger["words"]}
    rows[d.REFERENCE] = {s: entry({3: 999}) for s in r.STEPS}
    rows[d.complete(questions[0], "01")] = {s: entry({0: 6, 1: 8}) for s in r.STEPS}
    result = g.grade(questions, actions, ledger, rows)
    assert result["against"][g.CONTROL]["change"] == 24
    assert result["against"]["local"]["tie"] == 479
    assert result["policies"][g.PRIMARY]["robust"] == 481
    assert result["policies"][g.PRIMARY]["credit"] == 4 * 480 + 24
    assert result["policies"]["zero"]["distinct"] == 1
    assert not result["improved"]
    with pytest.raises(ValueError):
        g.grade(questions, actions, {**ledger, "unique": 480}, rows)
    del rows[d.REFERENCE]
    with pytest.raises(ValueError):
        g.grade(questions, actions, ledger, rows)


def test_release():
    if not g.REPORT.exists():
        pytest.skip("Pending registered choices and trajectories")
    result = g.checked(digest(g.REPORT))
    assert result["questions"] == 480 and result["denominator"] == 480 * 2 * 128 * 1_000_000
    assert result["launches"] == 1280 * (result["unique"] + 1)
    assert all(v["win"] + v["tie"] + v["loss"] == 480 for v in result["against"].values())
