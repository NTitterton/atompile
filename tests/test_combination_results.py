"""Two-phase sums, compatible edits and matched comparisons with all failures retained."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import combination_results as g
from nanollm.workshop import combination_forces as f

q, c = g.q, g.c


def fixture():
    # Make one response straddle the seam and let all other angles be constant.
    sites = ((0, 15),) + ((),) * 255
    values = np.zeros((16 + 255, 36), dtype="<i4")
    values[:16] = 3000
    values[0] = 4000
    values[1] = 2000
    values[4] = 1000
    values[5] = 8000
    values[16, 0] = c.MIN
    values[17, 1] = c.CLIP + 2
    tables = (f.Table(sites, values), f.Table(sites, np.zeros_like(values)))
    probes = f.observations(tables, "0" * 16)
    choices = {
        k: [q.candidates(probe, set()).get(k, probe.draft) for probe in probes]
        for k in g.act.ENTRIES
    }
    return tables, probes, choices


def test_swapped_phase_and_signed_check():
    tables, probes, choices = fixture()
    excluded = {q.game.read("1" + "0" * 15)}
    rows = g.at_site(0, tables, choices, probes, excluded)
    assert rows == g.at_site(0, tables[::-1], choices, probes, excluded, True)
    row = rows[0]
    winner = "1" + "0" * 14 + "1"
    assert row["selected"]["independent"] == winner
    x = g.w.observed(row, "independent")
    assert x["missed"] == [1] + [0] * 7 and x["clipped"] == [0, 1] + [0] * 6
    assert x["edits"] == 2 and x["overlap"] == 3
    assert x["interaction"] == [(64 - 4 - 1 + 16) * 10**6] * 8
    assert x["cost"] == [c.MISS**2 + 64 * 10**6, c.CLIP**2 + 64 * 10**6] + [64 * 10**6] * 6
    for name in ("draft", "single", "separate"):
        assert g.w.observed(row, name)["interaction"] == [0] * 8
    assert g.w.observed(row, "single")["illegal"]
    assert row["hindsight"]["skipped"] == 1
    assert row["hindsight"]["word"] == "1" + "0" * 13 + "10"
    assert g.summarize(rows, ["single"])["complete"] == 0
    assert g.summarize(rows, ["independent"])["failed"] == 1
    assert g.summarize(rows, [g.HINDSIGHT])["exact"] == 15
    with pytest.raises(ValueError, match="phase"):
        g.at_site(0, tables[:1], choices, probes, set())
    with pytest.raises(ValueError, match="measurements"):
        g.at_site(0, tables, choices, probes[::-1], set())


def test_checks():
    tables, probes, _ = fixture()
    terms = c.band(f.windows(tables), 0)
    word = probes[0].draft
    ticks = f.rotation(tables, word)[:, :8]
    with pytest.raises(ValueError, match="512"):
        g.measure(terms, probes[0], word, ticks[::2], set())
    with pytest.raises(ValueError, match="disagree"):
        g.measure(terms, probes[0], word, ticks + 1, set())
    with pytest.raises(ValueError, match="separated"):
        g.measure(terms, probes[1], word, ticks, set())
    for damaged in [terms[:, :15], -terms, terms.astype(float)]:
        with pytest.raises(ValueError):
            g.solution(damaged, set())


def test_across_drafts():
    rng = np.random.default_rng(8314)
    terms = rng.integers(0, 30, (8, 16, 256))
    # Direct enumeration over two choices on the four active teeth, including
    # a seam interaction, with all other cuts made too expensive to select.
    restricted = (14, 15, 0, 1)
    terms[:, ~np.isin(np.arange(16), restricted)] = 0
    for i in range(16):
        terms[:, i, c.LETTERS[:, 0] > int(i in restricted)] += 10000
    words = np.zeros((16, 16), int)
    words[:, restricted] = (np.arange(16)[:, None] >> np.arange(4)) & 1
    costs = q.observed(terms, words).sum(1)
    order = sorted((int(v), q.encode(row)) for v, row in zip(costs, words, strict=True))
    blocked = {q.game.read(word) for _, word in order[:4]}
    for reverse in (False, True):
        item = g.solution(terms, blocked, reverse)
        assert item == dict(cost=order[4][0], word=order[4][1], skipped=4)


def test_large_pair():
    x = c.per_load(np.full((512, 8), c.MIN, dtype="<i4"), True)
    y = c.per_load(np.zeros((512, 8), dtype="<i4"), False)
    row = dict(results={"a": x, "b": y}, selected=dict(a="a", b="b"))
    compare = g.pair([row] * 480, ["a"] * 3, ["b"] * 3)
    assert compare["worst_ticks"] > 2**63
    assert compare["worst"] == compare["mean"] == 72_000_000
    assert compare["higher"] == 480 and compare["changed"] == 1440
    assert g.pair([row], ["a", "b"], ["b", "a"])["tied"] == 1
    with pytest.raises(ValueError):
        g.pair([row], ["a", "b"], ["b"])


def test_summary():
    tables, probes, choices = fixture()
    rows = g.at_site(0, tables, choices, probes, set())
    puts = [dict(rows[i % 15], id=i) for i in range(480)]
    selections = {k: v * 32 for k, v in choices.items()}
    indices = {k: [0] * 480 for k in g.act.TESTERS}
    probs = {k: np.full((480, 8), 1 / 8) for k in indices}
    report = g.grade(puts, selections, indices, probs)
    main = report["primary"]
    assert main["requests"] == 480 and main["pairs"] == 1440
    assert main["lower"] == 480 and main["worst"] == pytest.approx((16 - 64) / 512)
    assert report["policies"]["ranked/league"]["failed"] == 96
    assert all(x["primary"]["requests"] == 120 for x in report["offsets"])
    assert len(report["testers"]) == 6
    for name, data in report["testers"].items():
        assert data["worst"] == pytest.approx(
            report["policies"][name.replace("/tester-", "/league-")]["worst"]
        )
        assert data["regret"] == 0
    invalid = deepcopy(selections)
    invalid["draft"][8] = "3" * 16
    with pytest.raises(ValueError, match="submitted"):
        g.grade(puts, invalid, indices, probs)
    broken = deepcopy(indices)
    broken.pop(g.act.TESTERS[0])
    with pytest.raises(ValueError):
        g.grade(puts, selections, broken, probs)


def test_without_signed():
    tables, probes, choices = fixture()
    rows = g.at_site(0, tables, choices, probes, set())
    for row, probe in zip(rows, probes, strict=True):
        g.check_row(row, probe, set())
    for key, value in [
        ("missed", -1),
        ("clipped", True),
        ("unclipped", 0),
        ("cost", 1),
        ("interaction", 12),
    ]:
        copy = deepcopy(rows[0])
        g.w.observed(copy, "draft")[key][0] = value
        with pytest.raises(ValueError):
            g.check_row(copy, probes[0], set())
    row = deepcopy(rows[1])
    g.w.observed(row, "independent")["unclipped"][0] += 1
    with pytest.raises(ValueError):
        g.check_row(row, probes[1], set())
    with pytest.raises(ValueError):
        g.check_row(rows[1], probes[1], {q.game.read(rows[1]["hindsight"]["word"])})
