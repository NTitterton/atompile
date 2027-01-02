"""Guard joint work, start identities, within-pair draws and the strict decision rule."""

import hashlib

import numpy as np
import pytest

from atompile import outer_scores as g
from atompile.fetch import digest

d, r = g.d, g.r


def prompts():
    original = r.p.design(r.settings()["sources"][str(d.PLAN)])["test"]
    return sorted(original, key=d.holes)


def entry(cases):
    mask = sum(1 << i for i in cases)
    data = np.array([[1_000_000, v, v] for _, v in sorted(cases.items())], np.int64).reshape(-1, 3)
    return r.score.Result((r.score.ALL,) * 4 + (mask,), data, "a" * 64).pack()


def test_one_based_limits():
    questions = prompts()
    weights = np.arange(480, dtype=np.int64) ** 2 - 70000
    delta = {key: weights.copy() for key in g.OTHERS}
    delta["zero"][:] = 0
    delta["visible_fixed"] = -weights
    ticket = g.sensitivity(questions, delta)
    assert ticket["seed"] == 270102401 and ticket["draws"] == 20000
    rng = np.random.default_rng(270102401)
    chunks = []
    for _ in range(20):
        draw = rng.integers(4, size=(1000, 480))
        chosen = draw + 4 * (np.arange(480) // 4)
        chunks.extend(weights[chosen].sum(axis=1).tolist())
    totals = sorted(chunks)
    check = ticket["bands"][g.CONTROL]
    assert check["sha256"] == hashlib.sha256(np.asarray(chunks, dtype="<i8").tobytes()).hexdigest()
    assert check["limits"] == [totals[499], totals[19500]]
    assert ticket["bands"]["visible_fixed"]["limits"] == [-totals[19500], -totals[499]]
    assert ticket["bands"]["zero"]["zero"] == 20000
    assert ticket["bands"]["zero"]["interval"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        g.sensitivity(questions[::-1], delta)
    with pytest.raises(ValueError):
        g.sensitivity(questions, {**delta, "zero": weights.astype(float)})


def test_all_policies_shared_drawings():
    questions = prompts()
    actions = {k: ["00"] * 480 for k in g.METHODS}
    actions[g.PRIMARY][0] = "01"
    ledger = g.ledger_for(questions, actions)
    assert len(ledger["words"]) == 482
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
        g.grade(questions, actions, {**ledger, "words": ledger["words"][:-1]}, rows)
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


def test_overlap_requires_identical_wheel_and_reference():
    questions = prompts()
    a = {k: ["00"] * 480 for k in g.o.POLICIES}
    b = {k: ["00"] * 480 for k in r.METHODS}
    b["fine_league"][0] = "12"
    a[g.PRIMARY][0] = "12"
    a[g.PRIMARY][1] = "12"
    first = g.earlier.ballot.measurement(questions, b)
    jobs = g.partition(questions, a, b)
    assert jobs["measure"] == [d.REFERENCE, d.complete(questions[1], "12")]
    assert len(jobs["reuse"]) == 481 and jobs["additional"] == 2560
    old = {w: dict(wheel=w) for w in first["words"]}
    new = {w: dict(wheel=w) for w in jobs["measure"]}
    union = g.joined(jobs, new, old)
    assert set(union) == set(jobs["ledger"]["words"]) and len(union) == 483
    for invalid in ({}, {**new, d.REFERENCE: {"wheel": "x"}}, {**new, jobs["reuse"][0]: {}}):
        with pytest.raises(ValueError):
            g.joined(jobs, invalid, old)
    with pytest.raises(ValueError):
        g.joined(jobs, new, {**old, **new})
    with pytest.raises(ValueError):
        g.partition(questions, {**a, "other": []}, b)
    with pytest.raises(ValueError):
        g.partition(questions, {**a, g.PRIMARY: ["00"] * 479}, b)


def test_complete_schedule_separates_the_ballot_from_the_answers(tmp_path, monkeypatch):
    rows = prompts()
    outer = {k: ["01"] * 480 for k in g.o.POLICIES}
    original = {k: ["00"] * 480 for k in r.METHODS}
    questions, votes, rewards = ("a" * 64, "b" * 64, "c" * 64)
    new = dict(questions=questions, choices=outer)
    reference = dict(
        job=dict(questions=questions),
        choices=original,
        measurement=g.earlier.ballot.measurement(rows, original),
    )
    monkeypatch.setattr(g.ballot, "locked", {votes: new}.__getitem__)
    monkeypatch.setattr(g.earlier.ballot, "locked", {rewards: reference}.__getitem__)
    monkeypatch.setattr(r, "fresh", {questions: rows}.__getitem__)
    monkeypatch.setattr(g, "PLAN", tmp_path / "plan.json")
    plan = g.schedule(votes, rewards)
    assert plan["votes"] == votes and plan["rewards"] == rewards and plan["questions"] == questions
    assert plan["choices"] == outer | {k: original[k] for k in g.o.REFERENCES}
    assert len(plan["measure"]) == 481 and len(plan["reuse"]) == 480
    g.PLAN.write_bytes(d.encode(plan))
    reloaded = g.locked(digest(g.PLAN))
    assert reloaded == plan
    reloaded["choices"]["local"][0] = "22"
    g.PLAN.write_bytes(d.encode(reloaded))
    with pytest.raises(ValueError, match="Changed union"):
        g.locked(digest(g.PLAN))


def test_published_schedule():
    if not g.PLAN.exists():
        pytest.skip("Awaiting both sets of decisions")
    plan = g.locked(digest(g.PLAN))
    assert not set(plan["measure"]) & set(plan["reuse"])
    assert plan["additional"] + 1280 * len(plan["reuse"]) == plan["ledger"]["launches"]
