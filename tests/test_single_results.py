"""Complete score replay on small manufactured panels, including failures and crossed histories."""

from itertools import product

import numpy as np
import pytest

from atompile import single_results as g

q, s, t = g.q, g.task, g.t


def example(i):
    parent = "3" * 64
    candidates = [
        [-1, [1, 3], 0, 261, 12, 300],
        [-1, [1, 5], 0, 261, 12, 1500 + i],
        [1, [7, 8], 30, 255, 42, 1800],
    ]
    if i % 3:
        candidates.append([1, [9, 10], 30, 255, 42, 1800])
    chains = sorted(candidates, key=lambda c: s.a.order(parent, c[0], c[1]))
    pairs = [[chains.index(x), chains.index(y)] for x in candidates[:2] for y in candidates[2:]]
    return dict(id=str(i), parent=parent, chains=chains, pairs=pairs, screen="+" * len(pairs))


def frames():
    rows = [example(i) for i in range(6)]
    parents = [
        dict(id=r["id"], branch=g.old.ARMS[i % 2], seed=15 + i // 2) for i, r in enumerate(rows)
    ]
    ids = [r["id"] for r in rows]
    panel = s.catalog(rows)
    n = len(panel.labels)
    initial = {k: np.zeros((n, w), dtype="f") for k, w in q.READS.items()}
    for name, (branch, arm, _) in q.ROLES.items():
        if arm == "league" and branch == "guided":
            for i, row in enumerate(rows):
                initial[name][panel.index[i, row["pairs"][-1][0]], 0] = 3.0
    submitted, attacks = q.compare(rows, {w: q.encode(initial, n) for w in q.WAYS})
    combined = dict(ids=ids, decisions={k: dict(moves=[0] * 6) for k in t.DESIGNERS})
    old = dict(
        ids=ids,
        answers=dict(
            controls={k: [0] * 6 for k in t.CONTROLS},
            **{
                view: dict(
                    designers={k: [0] * 6 for k in t.DESIGNERS},
                    testers={k: [0] * 6 for k in t.TESTERS},
                )
                for view in t.VIEWS
            },
        ),
    )
    gains = []
    for row in rows:
        values = np.zeros((len(row["pairs"]), 16), dtype=np.int64)
        values[len(values) // 2 :, :8] = 2000
        values[len(values) // 2 :, 8:] = -6000
        gains.append(values)
    return list(zip(parents, rows, strict=True)), gains, submitted, old, combined, attacks


def test_matched_repeated_histories_and_grid_flip():
    report, raw = g.grade(*frames())
    assert report["primary"]["mean"] == 0.5
    assert report["primary"]["pass_change"] == 1.0
    assert report["primary"]["higher"] == 6
    assert report["primary"]["groups"]["aliases"]["drawings"] == 4
    assert report["primary"]["score_range"]["lower"] == 0.5
    table = report["grids"]["shifted"]
    assert table["paired"]["guided-league vs prior"]["mean"] == -0.75
    assert table["players"]["guided-league"]["decisions"] == 18
    assert table["players"]["guided-league"]["passes"] == 0
    assert table["players"]["guided-league"]["any_weaker"] == 1.0
    assert table["testers"]["shared"]["guided-tester-2731503"]["mixed"] == pytest.approx(
        -0.75, rel=0, abs=1e-15
    )
    assert raw["drawings"][0]["measured"][1] == [1] + [2000] * 8 + [-6000] * 8
    assert len(raw["drawings"][1]["selected"]) == len(raw["players"])


def test_unresolved_is_never_filtered():
    args = frames()
    args[1][0][1] = t.FAILED
    report, _ = g.grade(*args)
    assert report["unresolved"] == 1
    assert report["primary"]["mean"] == 0.25
    assert report["primary"]["pass_change"] == pytest.approx(5 / 6)
    assert report["primary"]["score_range"]["leave_history"]["15"] == 0.5
    assert report["grids"]["original"]["players"]["guided-league"]["failed_total"] == 3


def test_crossed_reference_unequal_counts():
    sources = [15, 16, 16, 17, 17, 17]
    delta = np.arange(18, dtype=float).reshape(3, 6)
    result = g.crossed(delta, sources)
    ref = []
    for models in product(range(3), repeat=3):
        for groups in product([15, 16, 17], repeat=3):
            ref.append(
                np.mean(
                    [
                        delta[i, k]
                        for j in groups
                        for i in models
                        for k, gid in enumerate(sources)
                        if gid == j
                    ]
                )
            )
    assert result["draws"] == len(ref) == 729
    assert result["lower"] == pytest.approx(np.quantile(ref, 0.025))
    assert result["upper"] == pytest.approx(np.quantile(ref, 0.975))
    assert result["minimum"] == 0.0
    assert result["maximum"] == 16.0
    assert result["leave_history"]["17"] == 7.0
    assert result["leave_model"][str(t.SEEDS[1])] == 8.5
    for v in (sources[:-1], [15, 15, 16, 16, 16, 16]):
        with pytest.raises(ValueError):
            g.crossed(delta, v)


@pytest.mark.parametrize("bad", range(6))
def test_refuse_wrong_controls_or_grades(bad):
    data = frames()
    if bad == 0:
        data[1][2][2][1] = t.FAILED
    if bad == 1:
        data[3]["ids"][1] = "changed"
    if bad == 2:
        data[4]["decisions"]["base"]["moves"][0] = 2
    if bad == 3:
        data[5]["shared"]["guided-tester-2731503"][0, 2] = 10
    if bad == 4:
        data[2]["answers"]["shared"]["designers"]["prior"][0] = 1
    if bad == 5:
        data[0][0][0]["seed"] = "bad"
    with pytest.raises(ValueError):
        g.grade(*data)
