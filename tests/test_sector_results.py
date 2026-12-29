"""Check the paired analysis on deliberately unequal groups and remapped letters."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import sector_results as r


@pytest.fixture
def experiment():
    tasks = []
    values = []
    for search in r.BRANCHES:
        for seed in r.ORIGINS:
            for _ in range(2 if seed == r.ORIGINS[0] else 1):
                menu = dict(
                    id=str(len(tasks)),
                    seed=seed,
                    branch=search,
                    pair_mDa=122000000,
                    spring_A2=333,
                    options=[
                        dict(features=[2, 1, 150, 0, 22, 151, 0, i, 2 * i, i]) for i in range(6)
                    ],
                )
                tasks.append(menu)
                y = np.ones((7, 16))
                y[1, :] = 1.001
                y[2, :8] = 1.003
                y[3, :7] = 1.004
                y[4, 8:] = 1.008
                y[5, :] = 0.95
                if len(tasks) == 1:
                    y[2] = 0.97
                values.append(y)
    n = len(tasks)
    controls = dict(first=[0] * n, loss=[0] * n, gain=[5] * n, net=[5] * n, ridge=[2] * n)
    predictions = dict(controls=controls)
    for mode in r.g.MODES:
        labels = {}
        scores = {}
        for name in r.PLAYERS:
            tester = name.endswith("-tester")
            z = np.zeros((n, 8 if tester else 14 if name == "base" else 6))
            a = 7 if tester else 1 if name.endswith("-league") else 0
            if not tester:
                a = r.g.permutation(mode)[a]
            labels[name] = [a] * n
            if name == "base":
                z[:, 13] = -0.25
            if not tester:
                z[:, a] = 0.5
            scores[name] = z.tolist()
        predictions[mode] = dict(logits=scores, choices=labels)
    return tasks, values, predictions


def test_tiny(experiment):
    summary = r.grade(*experiment)
    assert summary["count"] == 8 and len(summary["panels"]) == 6
    assert summary["primary"]["change"] == 7 / 8
    assert summary["primary"]["balanced"] == pytest.approx(5.5 / 6)
    assert summary["primary"]["improved"] == 7
    assert summary["primary"]["ties"] == 1
    primary = summary["panels"]["main.2000"]
    assert primary["attainable"] == 7
    assert primary["results"]["random"]["score"] == pytest.approx((7 / 8 + 7 / 16) / 6)
    assert primary["results"]["oracle"]["score"] == pytest.approx((7 + 7 / 16) / 8)
    assert primary["results"]["league"]["any_weaker"] == 1 / 8
    assert primary["results"]["league"]["mean_change_ppm"] == pytest.approx(-1125)
    assert primary["results"]["league"]["choices"] == [0, 24, 0, 0, 0, 0]
    assert primary["relabelled"]["league"]["same"] == [8, 8, 8]
    assert primary["tester"]["2731505"]["greedy"] == 1 / 8
    assert summary["panels"]["shift.2000"]["results"]["league"]["score"] == 0
    assert summary["panels"]["main.500"]["results"]["base"]["score"] == 1
    assert summary["panels"]["main.5000"]["zero"] == 8


@pytest.mark.parametrize(
    "what", ["control", "missing", "label", "dtype", "width", "tester", "scores", "group"]
)
def test_bad(experiment, what):
    tasks, x, pred = deepcopy(experiment)
    branch = pred["ordered"]
    if what == "control":
        pred["controls"]["gain"][0] = 0
    if what == "missing":
        branch["logits"].pop("base")
    if what == "label":
        branch["choices"]["base"][0] = True
    if what == "dtype":
        branch["logits"]["base"][0][0] = 0.12345678901
    if what == "width":
        branch["logits"]["base"][1].pop()
    if what == "tester":
        branch["choices"]["2731504-tester"][0] = 1
    if what == "scores":
        x[0][1, 2] = 1.002
    if what == "group":
        tasks[-1]["seed"] = 999
    with pytest.raises(ValueError):
        r.grade(tasks, x, pred)
