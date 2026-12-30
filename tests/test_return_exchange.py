"""Verify the single missed cycle, both presentation orders, and a feedback shortlist."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from atompile import return_exchange as g


def test_narrow_target():
    note = json.loads(Path("reports/service-loads.json").read_bytes())
    assert g.identify(note)["mass_mDa"] == 130736706
    note["bodies"][g.PARENT]["levels"]["high"]["directions"]["04-"]["returns"] = True
    with pytest.raises(ValueError):
        g.identify(note)
    for bad in ([1, 1], [7, 1], [], [True, 3]):
        with pytest.raises(ValueError):
            g.stamp(bad)


def test_order():
    ends = [[-1, [1, 2], 17, 25, -1, 2], [1, [3, 4], 160, 29, 0, 4], [1, [5, 6], 32, 20, 1, 8]]
    ends.sort(key=lambda x: g.game.order(g.PARENT, *x[:2]))
    idx = {c[1][0]: i for i, c in enumerate(ends)}
    row = dict(
        id="sample",
        parent=g.PARENT,
        pairs=[[idx[1], idx[k]] for k in [3, 5]],
        chains=ends,
        screen="++",
    )
    g.game.check(row)
    linear = dict(center=[0.0] * 18, scale=[1.0] * 18, intercept=0.0, slopes=[0.0] * 18)
    scores = {}
    for v, factor in [("original", 1), ("reverse", -1)]:
        data = {}
        for name in g.choices.PLAYERS:
            vals = [0.0] * g.choices.width(name, 3)
            if name in g.contest.t.DESIGNERS:
                vals[:3] = [float(i == idx[5]) for i in range(3)][::factor]
            data[name] = [vals]
        scores[v] = data
    effect = g.nominate(row, linear, scores)
    assert effect["unique"] == [0, 1]
    assert effect["primary"] == effect["reversed"]
    assert effect["primary"]["moves"]["linear"] == 0
    assert effect["primary"]["moves"]["league"] == 1
    assert effect["primary"]["votes"]["direct"]["votes"] == 3
    bad = deepcopy(scores)
    del bad["reverse"]
    with pytest.raises(ValueError):
        g.nominate(row, linear, bad)


def test_extra_round_only_passes():
    plan = dict(children=[dict(k_A2=[float(i)] * 4) for i in range(g.TOTAL)])
    row = dict(margin_mdeg=1.0, valid=True, returns=True, passed=True, back=dict(max_A=0.0001))
    results = {i: deepcopy(row) for i in range(g.TOTAL)}
    results[0]["passed"] = False
    results[8]["back"]["max_A"] = 0.0
    assert g.additions(plan, [1, 87], results) == {"margin": 2, "return": 8, "stiffness": 86}
    results[5]["returns"] = False
    with pytest.raises(ValueError):
        g.additions(plan, [1, 87], results)
    for x in results.values():
        x["passed"] = False
    assert g.additions(plan, [0], results) == {}
    del results[2]
    with pytest.raises(ValueError):
        g.additions(plan, [0], results)
