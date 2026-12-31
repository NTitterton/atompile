"""Regrade a frozen trajectory even when a different screen changes the verdict."""

import copy

import pytest

from nanollm.workshop import repair_rounds as r

m, x, g = r.score, r.x, r.g


def example():
    w = "0" * 16
    p = x.Route(w, w)
    allowed = x.Exclusions(frozenset(), frozenset())
    drafts = [w]
    path = []
    seen = {w: x.s.Outcome(1, 0, "f" * 64)}
    # First move wins, second loses, third wins on the fast screen.
    for total in (2, 1, 4):
        move = p.propose(list(range(48)), allowed)
        word = move["target"]
        seen[word] = x.s.Outcome(2**total - 1, 0, "e" * 64)
        p, stats = p.apply(move, seen)
        path.append(dict(**move, **stats, installed=p.current))
    return (
        drafts,
        {k: [copy.deepcopy(path)] for k in x.REPLAY},
        {w: v.passed for w, v in seen.items()},
    )


def test_fixed_installations():
    drafts, paths, screen = example()
    w = drafts[0]
    row = paths["original"][0]
    a, b, c = [q["target"] for q in row]
    assert row[2]["parent"] == a
    result, trials = m.panel(drafts, paths, screen, screen, direct=True)
    assert result["unique"] == 4 and result["attempts"] == 9
    assert result["starts_changed"] == 0 and result["final"]["mean"] == 0
    assert result["final"]["same_installed"] == 1
    assert "paired95" not in result["final"]
    assert [k["installed_from_initial"] for k in trials["original"][0]] == [1, 1, 3]
    revised = {w: 7, a: 1, b: 3, c: 2}
    report, details = m.panel(drafts, paths, screen, revised, direct=True)
    assert [p["installed"] for p in details["league"][0]] == [a, a, c]
    stats = [q["policies"]["league"] for q in report["rounds"]]
    assert [v["gain"]["total"] for v in stats] == [-2, -2, -2]
    assert [v["accepted_but_drops"] for v in stats] == [1, 0, 0]
    assert [v["accepted_but_flat"] for v in stats] == [0, 0, 1]
    assert [v["rejected_but_improves"] for v in stats] == [0, 1, 0]
    assert stats[2]["lost"] == 2 and stats[2]["recovered"] == 0
    assert stats[1]["proposed"]["total"] == -1
    assert sum(stats[2]["by_condition"]) == -2


@pytest.mark.parametrize(
    "field,bad",
    [
        ("accepted", True),
        ("accepted", 0),
        ("action", True),
        ("target", None),
        ("gain", 100),
        ("installed", "3" * 16),
        ("parent", "2" * 16),
        ("loss", 0),
        ("starts", 5),
        ("eligible", "000000000000"),
    ],
)
def test_reject_changed_paths(field, bad):
    drafts, paths, screen = example()
    paths["original"][0][1][field] = bad
    with pytest.raises(ValueError):
        m.panel(drafts, paths, screen, screen, direct=True)


def test_limits():
    drafts, paths, screen = example()
    with pytest.raises(ValueError):
        m.panel(drafts, paths, screen, screen)
    with pytest.raises(ValueError):
        m.panel(drafts, paths, screen, {}, direct=True)
    with pytest.raises(ValueError):
        m.trajectory(drafts[0], paths["neighbors"][0][:-1], screen, screen)
    for k in (-1, 2**128, True, 0.5):
        with pytest.raises(ValueError):
            m.counts(1, k)


def test_groups_stay_paired():
    rows = [
        dict(parent=str(i), proposal=str(i), installed=str(i), installed_from_initial=i // 32)
        for i in range(128)
    ]
    other = [dict(r, installed_from_initial=1) for r in rows]
    pair = m.match(rows, other)
    assert pair["mean"] == 0.5 and pair["wins"] == 64
    assert pair["ties"] == pair["losses"] == 32
    assert pair["paired95"][0] < 0.5 < pair["paired95"][1]
    same = m.match(rows, rows)
    assert same["paired95"] == [0, 0] and same["same_installed"] == 128


def test_published_repeated_paths():
    if not m.OUT.exists():
        pytest.skip("Complete the three rounds first")
    doc, state = r.recorded(r.t.pin(m.OUT))
    assert doc["attempts"] + doc["no_move"] == 9 * 128 * 3
    assert doc["unique"] == len(state.seen)
    assert doc["starts_changed"] == 0
    assert doc["final"]["requests"] == 128
    assert doc["bootstrap"]["draws"] == 10000
    for k in x.POLICIES:
        for row in doc["rounds"]:
            stats = row["policies"][k]
            assert stats["gain"]["negative"] == 0
            assert (
                stats["accepted_but_drops"]
                == stats["accepted_but_flat"]
                == stats["rejected_but_improves"]
                == 0
            )
