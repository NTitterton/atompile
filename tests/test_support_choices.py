"""Rotation, leakage and receipt checks for matched restoration decisions."""

import json
from copy import deepcopy

import numpy as np
import pytest

from atompile import support_decisions as g
from atompile.fetch import digest

p = g.p


def example(n=4):
    def query(split, j):
        return dict(
            id=f"{split}-{j // 2:03d}-{j % 2}",
            removed=[0, 2, 5, j % 2 + 10, 15 if split == "test" else 9],
            menu=[46, 12, 31, 5],
            inputs=dict(fills=[[8, 10, 12, 0, i] for i in (12, 400, 200, 120)]),
        )

    train = [query("train", i) for i in range(4)]
    test = [query("test", j) for j in range(n)]
    raw = np.arange(64).reshape(4, 4, 4) * 100000 - 3000000
    labels = [dict(id=r["id"], margins=a.tolist()) for r, a in zip(train, raw, strict=True)]
    return dict(train=train, test=test, labels=labels)


def archive(n=4):
    return {
        str(i): g.pack({k: np.zeros((m, 20), np.float32) for k in g.order(False)}, m)
        for i, m in enumerate(g.sizes(n))
    }


def test_rotations():
    board = example()
    z = g.unpack(archive(), 4)
    for key, m in z.items():
        for i, row in enumerate(m):
            row[-16:] = np.arange(16) % 4
            if key != "base":
                row[(2 - i) % 4] = 10
                for j in range(4):
                    row[4 + 4 * j + (j + i) % 4] = 8
    a = g.summary(board, {"0": g.pack(z, 16)})
    assert a["restoration"]["gain"] == [12] * 4
    assert a["restoration"]["native"] == [5] * 4
    assert a["diameter"]["native"] == [[3] * 4] * 4
    for key in g.PLAYERS:
        assert a["restoration"][key] == [31] * 4
        assert a["diameter"][key] == [[0, 1, 2, 3]] * 4
    assert a["restoration"]["train-mean"] == [5] * 4
    assert a["diameter"]["mode"] == [[0] * 4] * 4


def test_only_the_correct_player_can_answer():
    board = example()
    z = g.unpack(archive(), 4)
    for role, phase, seed in g.MODELS:
        scores = z[f"{role}-{phase}-{seed}"]
        if role == "design":
            scores[:, 4::4] += 10
        else:
            for i, row in enumerate(scores):
                row[(2 - i) % 4] += 10
    before = g.summary(board, archive())
    changed = g.summary(board, {"0": g.pack(z, 16)})
    assert before == changed


def test_no_base_drift():
    test = example()["test"]
    rng = np.random.default_rng(120)
    raw = rng.standard_normal((16, 20), np.float32)
    z = {"0": g.pack({k: raw.copy() for k in g.order(False)}, 16)}
    for key, x, y in g.probabilities(test, z):
        if key != "native":
            np.testing.assert_allclose(
                x, np.exp(g.game.logsoft(g.game.inputs(test))), rtol=0, atol=1e-14
            )
            np.testing.assert_allclose(y, 0.25, rtol=0, atol=1e-14)


def test_decide_on_mean_probability_not_majority():
    board = example()
    z = g.unpack(archive(), 4)
    for i, s in enumerate(p.SEEDS):
        for j, row in enumerate(z[f"design-league-{s}"]):
            row[((1 if i < 2 else 2) - j) % 4] += 0.1 if i < 2 else 12.0
    decision = g.summary(board, {"0": g.pack(z, 16)})["restoration"]
    assert all(decision[f"league-{s}"] == [12] * 4 for s in p.SEEDS[:2])
    assert decision["league"] == [31] * 4


def test_keys_and_ties():
    row = example()["test"][0]
    assert g.pick(row, np.array([1 + 1e-12, 1, 0, 1])) == 5
    assert g.pick(row, np.array([1 + 1e-10, 1, 0, 1])) == 46
    with pytest.raises(ValueError):
        g.axes(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError):
        g.pick(row, np.array([np.inf, 0, 0, 1]))


def test_regression_against_dual():
    board = example()
    test = board["test"]
    test[-1]["menu"][0] = 13
    train = board["train"]
    raw = np.array([t["margins"] for t in board["labels"]])
    est = g.ridge(train, raw, test, 4)

    def similarity(x, y):
        out = []
        for left, k in ((a, i) for a in x for i in a["menu"]):
            out.append(
                [
                    (1 + int(k == j)) * (1 + len(set(left["removed"]) & set(right["removed"])))
                    for right in y
                    for j in right["menu"]
                ]
            )
        return np.array(out, dtype=float)

    weights = np.linalg.solve(
        similarity(train, train) + 4 * np.eye(16), raw.reshape(16, 4) / p.SCALE
    )
    expected = similarity(test, train) @ weights
    np.testing.assert_allclose(est.reshape(16, 4), expected, rtol=0, atol=2e-14)


@pytest.mark.parametrize("n", [4, 96, 100, 192])
def test_all_parts(n):
    raw = archive(n)
    z = g.unpack(raw, n)
    assert len(z) == 19 and sum(v.size for v in z.values()) == g.total(example(n))
    assert len(g.p.encode(raw)) < g.LIMIT
    z["base"][0, -1] = np.inf
    with pytest.raises(ValueError):
        g.pack(z, 4 * n)
    with pytest.raises(ValueError):
        g.unpack({}, n)
    raw["0"].pop("base")
    with pytest.raises(ValueError):
        g.unpack(raw, n)


def test_two_traversals():
    raw = archive(100)
    jobs = {"a": "b"}
    groups = {str(j): dict(mode="test", part=j) for j in (0, 1)}
    prompts = dict(groups={"test": groups})

    def note(j, r):
        return dict(
            job=jobs,
            part=j,
            case="test",
            order=g.order(r),
            tensor="0" * 64,
            scores=g.stamp(raw[str(j)]),
            prefix=dict(plan=groups[str(j)], sha256=str(j) * 64),
        )

    reports = [[note(j, r) for j in ((1, 0) if r else (0, 1))] for r in (False, True)]
    g.validate_runs(jobs, reports, raw, prompts)
    damaged = deepcopy(reports)
    damaged[1][1]["prefix"]["sha256"] = "f" * 64
    with pytest.raises(ValueError):
        g.validate_runs(jobs, damaged, raw, prompts)
    with pytest.raises(ValueError):
        g.validate_runs(jobs, reports[:1], raw, prompts)


@pytest.mark.skipif(not p.PICKS.exists(), reason="Await support decisions")
def test_real():
    board, votes = g.verify(digest(p.QUESTIONS), digest(p.PICKS))
    assert len(board["test"]) == len(votes["order"])
    assert len(votes["restoration"]) == 16 and len(votes["diameter"]) == 15
    assert g.total(board) == json.loads(p.PICKS.read_bytes())["scores"]
