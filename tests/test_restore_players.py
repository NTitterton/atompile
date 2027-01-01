"""Reproduce old removal scores and catch misalignment of the sixth path."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import restore_players as g


def history():
    cfg = g.r.config()
    earlier, doc = g.history(cfg)
    add = [[1, [5000 + 2 * i, 5001 + 2 * i], 5, 220 + i, -10, 400] for i in range(g.r.RESTORES)]
    f = dict(chains=earlier["chains"] + add, ppm=earlier["loss_ppm"] + [400.2] * len(add))
    f["labels"] = list(g.r.panel(f).labels)
    indices = [f["labels"].index(tag) for tag in earlier["labels"]]
    assert len(f["labels"]) == 97
    data = {}
    for key in g.old.READS:
        block = np.zeros((97, 2), np.float32)
        block[indices] = doc["raw"]["logits"][key]
        data[key] = block.tolist()
    return earlier, doc, f, indices, data


def test_prior_and_exact_contrasts():
    prior, ref, f, index, raw = history()
    points = g.scores(f, g.decode(raw, index, ref))
    groups, seeds = g.old.combine(prior, ref["raw"]["logits"])
    for name, z in (groups | seeds).items():
        np.testing.assert_array_equal(points[name][:20], z)
    assert all(points["prior"][:20] < 0)
    assert all(points["prior"][20:] > 0)
    assert list(points["unrounded"][20:]) == [400.2] * 77
    assert np.max(np.abs(points["league"][20:] - points["prior"][20:])) < 1e-15


@pytest.mark.parametrize("key", g.old.READS)
def test_old_scores_cannot_move(key):
    _, ref, _, index, raw = history()
    old = np.float32(raw[key][index[-1]][0])
    raw[key][index[-1]][0] = float(np.nextafter(old, np.float32(np.inf)))
    with pytest.raises(ValueError, match="previous removal"):
        g.decode(raw, index, ref)


def test_bad_scores():
    _, ref, _, index, raw = history()
    for value in [[1.0], [1.0, float("nan")], [1.0, 1 / 3], [1.0, 1]]:
        x = deepcopy(raw)
        x["base"][0] = value
        with pytest.raises(ValueError):
            g.decode(x, index, ref)
    raw["base"].pop()
    with pytest.raises(ValueError):
        g.decode(raw, index, ref)


def dummy():
    rows = [
        dict(status="eligible", paths=[0, 1, 2, 3, 4, i], carbon_sha256=g.r.stamp(i), margin=i)
        for i in range(39)
    ]
    rows[7]["margin"] = None
    rows.append(dict(paths=[0, 1, 2, 3, 4, 41], status="imbalance"))
    return rows


def test_fill_index_is_local_and_ties_are_physical():
    rows = dummy()
    z = np.zeros(97)
    z[0] = 10
    z[27] = 1
    ranked = g.ordered(rows, z)
    assert ranked[0] == rows[7]
    assert g.score(rows[7], z) == 11 * g.trial.SCALE
    assert ranked[1] == rows[0]
    assert g.ordered(rows[::-1], z) == ranked
    assert g.ordered(rows, None)[-1] == rows[7]


def test_freeze_all_choices():
    rows = dummy()
    points = {n: np.zeros(97) for n in g.PLAYERS if n != "springs"}
    cfg = g.r.config()
    players, jobs = g.shortlist(cfg, rows, points)
    before, after = g.shortlist(cfg, rows[::-1], points)
    assert before == players and after == jobs
    assert len(players) == 16 and len(jobs) == 9
    assert players["springs"]["first"].endswith("-38")
    assert players["league"]["first"].endswith("-00")
    assert players["league"]["ties"] == 39 and len(players["prior"]["shortlist"]) == 32
    assert players["unrounded"]["refined"].endswith("-31")
    assert players["prior"]["rank"] == 32
    assert "four" not in players["unrounded"]
    assert "refined" not in players["base"]
    for v in players.values():
        assert v["first"] in jobs and v["first"] == v["shortlist"][0]
    with pytest.raises(ValueError):
        g.shortlist(cfg, rows[:31], points)


@pytest.mark.parametrize(
    "x", [[1] * 6, [0, 1, 2, 3, 4, 77], [0, 1, 3, 2, 4, 1], [0, 1, 2, 3, 4, False]]
)
def test_bad_id(x):
    with pytest.raises(ValueError):
        g.name(x)


@pytest.mark.skipif(not g.r.PICKS.exists(), reason="Awaiting restored path choices")
def test_release():
    doc = g.locked(g.digest(g.r.PICKS))
    assert 4 <= len(doc["jobs"]) <= 28 and len(doc["players"]) == 16
