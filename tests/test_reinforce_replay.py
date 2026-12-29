"""Test exact gain ranking, slot accounting and the final mass objective."""

from copy import deepcopy

import pytest

from atompile import reinforce as a


def move(remove, fill):
    return dict(remove=remove, fill=fill, added_mDa=a.deltas(remove, fill)[-1])


def sample(m, v):
    return dict(move=m, error=None, score_A2=v)


def test_rate():
    x = sample(move([], [[2, 3], [6, 8]]), 10.0000004)
    y = sample(move([], [[3, 4]]), 10.0000002)
    z = sample(move([], [[2, 4]]), 10.0000003)
    assert a.winner(10, [x, y]) == 0
    assert a.winner(10, [y, x]) == 1
    assert a.winner(10, [x, y, z]) == 2
    assert a.winner(11, [x, y, z]) is None
    assert a.winner(10, [dict(z, score_A2=None, error="Unrestrained mode"), x]) == 1
    with pytest.raises(ValueError):
        a.winner(10, [dict(z, error="Unrestrained mode")])
    for bad in (-1, 1.23456789, True, float("inf")):
        with pytest.raises(ValueError):
            a.scaled(bad)


@pytest.mark.parametrize(
    "drop,groups",
    [
        ([1, 2], [[1, 3]]),
        ([], [[3, 4], [2, 3]]),
        ([], [[1]]),
        ([0, 1], [[3, 4, 5]]),
        ([], [[4, 5], [2, 3]]),
        ([], [[1.0, 2.0]]),
        ([], [[1, 2, 2]]),
        ([], [[True, 2]]),
        ([], [[1, 11274]]),
        ([], [[9, 4]]),
        ([], [list(range(11))]),
        ([], []),
        ([], [[1, 2], [3, 4], [5, 6]]),
        ([1, 2], [[3, 4], [5, 6]]),
    ],
)
def test_unsupported(drop, groups):
    with pytest.raises(ValueError):
        a.deltas(drop, groups)


def play():
    ids = [1, 2, 3, 4, 5, 6, 7]
    u = a.stamp(ids)
    body = dict(body_carbons=ids, carbon_sha256=u, counts=[20, 10, 38], pair_mDa=a.START)

    def item(parent, trade, action=None):
        menu = ["exchange"] if trade else ["single", "double"]
        steps = {k: dict(available=0, skipped={}, solves=0) for k in menu}
        solves = []
        if action:
            steps[menu[0]].update(available=1, solves=1)
            uid = a.apply(parent, action)["carbon_sha256"]
            solves.append(dict(**sample(action, 11), carbon_sha256=uid))
        return dict(
            start=parent["carbon_sha256"],
            spring_A2=10,
            solves=solves,
            menu=steps,
            winner=0 if action else None,
        )

    g = item(body, False, move([], [[1, 2]]))
    q = dict(
        start=body,
        spring_A2=10,
        exchange=[item(body, True)],
        immediate=[g],
        after_exchanges=[item(body, False)],
    )
    cfg = dict(
        parents={"seed": u},
        exchange_steps=1,
        addition_steps=1,
        addition_candidates_per_class=1,
        exchange_candidates=1,
        pair_mDa=a.START,
        incumbent_mDa=a.LIMIT,
        reference_mDa=a.STOCK,
        ceilings_Da=list(a.CEILINGS),
    )
    return cfg, {"seed": q}


def test_replay():
    cfg, steps = play()
    q = a.nominees(cfg, steps)
    assert len(q["finalists"]) == 2
    start = cfg["parents"]["seed"]
    other = next(k for k in q["finalists"] if k != start)
    assert q["slots"]["seed/immediate"]["0"] == start
    assert q["slots"]["seed/immediate"]["100"] == other
    assert len(q["finalists"][start]["slots"]) == 11
    assert q["finalists"][other]["body"]["counts"] == [22, 12, 41]
    assert q["finalists"][other]["body"]["pair_mDa"] == a.START + 26038
    good = dict(status="passed", invalid=[], failed=[], loaded_mdeg=[38] * 4)
    bad = dict(good, status="failed", failed=[[1, "deflection"]], loaded_mdeg=[41] * 4)
    cases = {start: bad, other: good}
    result = a.standings(q, cases)
    assert result["saving_mDa"] == a.LIMIT - (a.START + 26038)
    assert result["lightest"] == other
    assert a.standings(q, {start: bad, other: bad})["lightest"] is None
    assert a.standings(q, {start: good, other: good})["lightest"] == start
    with pytest.raises(ValueError):
        a.standings(q, {start: good})
    with pytest.raises(ValueError):
        a.standings(q, {start: dict(bad, status="passed"), other: bad})
    q["slots"]["seed/immediate"]["0"] = other
    with pytest.raises(ValueError):
        a.standings(q, cases)


def test_changed_path():
    cfg, steps = play()
    for portion in [dict(winner=None), dict(winner=False), dict(spring_A2=9), dict(start="other")]:
        edited = deepcopy(steps)
        edited["seed"]["immediate"][0].update(portion)
        with pytest.raises(ValueError):
            a.nominees(cfg, edited)
    with pytest.raises(ValueError):
        a.nominees(dict(cfg, addition_steps=2), steps)
    steps["seed"]["immediate"][0]["solves"][0]["move"]["added_mDa"] = 40000
    with pytest.raises(ValueError):
        a.nominees(cfg, steps)
