"""Independent checks of coverage, starting sets, information and ordered edits."""

import itertools
import json

import pytest

from atompile import eight_moves as e
from atompile.fetch import digest

PLAN = "09f32de2b39c577c28a35f71fc387b677452b10e1cfa6c6ccd46b43bf2ba6051"


def starts():
    return [x["initial"] for x in json.loads(e.PLAN.read_bytes())["drawings"]]


def test_every_pair_is_used_on_every_turn():
    schedules = [e.order(i) for i in range(120)]
    e.verify_order(schedules)
    assert schedules[0] == tuple((i, 15 - i) for i in range(8))
    for i, row in enumerate(schedules):
        assert sorted(x for pair in row for x in pair) == list(range(16))
        assert row[0][1] == 15 if i % 8 == 0 else 15 not in row[0]
        assert row[1:] + row[:1] == schedules[8 * (i // 8) + (i + 1) % 8]
    for pairs in zip(*schedules, strict=True):
        assert sorted(pairs) == list(itertools.combinations(range(16), 2))
    with pytest.raises(ValueError):
        e.verify_order(schedules[::-1])


@pytest.mark.parametrize("bad", [120, -1, 1.0, False, "0"])
def test_schedule_out_of_range(bad):
    with pytest.raises(ValueError):
        e.order(bad)


def test_all_one_step_neighbors_and_pinned_drawings():
    assert digest(e.PLAN) == PLAN
    origin = e.locked(PLAN)
    assert origin == starts()
    assert e.settings()["draw"]["seed"] == 270101851
    assert len({y for i, w in enumerate(origin) for y in e.neighborhood(w, i)}) == 14520
    doc = json.loads(e.PLAN.read_bytes())
    assert doc["rejected"] == dict(history=14)
    assert (doc["history"], doc["blocked"]) == (317521, 17619)
    w = origin[0]
    alt = "2" if w[-1] != "2" else "3"
    x = w[:-1] + alt
    with pytest.raises(ValueError, match="neighbor"):
        e.verify(origin, {int(min((x * 2)[j : j + 16] for j in range(16)), 4)}, set())
    with pytest.raises(ValueError, match="neighbor"):
        e.verify(origin, set(), {int(x, 4)})
    with pytest.raises(ValueError, match="origin"):
        e.verify(origin, set(), {int(w, 4)})
    with pytest.raises(ValueError, match="duplicated"):
        e.verify(origin[:119] + origin[:1], set(), set())


def test_simultaneous_reads_original_but_keeps_past_answers():
    origin = starts()
    current = origin[:]
    expected = [list(w) for w in origin]
    answers = []
    for k in range(8):
        a = e.queries(origin, current, k, "league")
        b = e.queries(origin, current, k, "simultaneous")
        assert len(set(a)) == len(set(b)) == 120
        if k:
            assert a != b
        else:
            assert a == b
        codes = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            p, q = x.index("X"), x.index("Y")
            assert (p, q) == (y.index("X"), y.index("Y")) == e.order(i)[k]
            assert x == e.d.pattern("".join(expected[i]), (p, q))
            assert y == e.d.pattern(origin[i], (p, q))
            for site in (p, q):
                expected[i][site] = str((1 + int(expected[i][site])) % 4)
            codes.append(expected[i][p] + expected[i][q])
        answers.append(codes)
        current = e.apply(current, k, codes)
        assert current == list(map("".join, expected))
    out = e.paths(origin, dict.fromkeys(e.PLAYERS, answers))
    for row in out.values():
        assert row[0] == origin and row[-1] == current
        assert all(
            a != b for x, y in zip(origin, current, strict=True) for a, b in zip(x, y, strict=True)
        )
    with pytest.raises(ValueError, match="Future tooth"):
        e.queries(origin, current, 7, "simultaneous")


def test_incomplete_path_and_invalid_answer():
    origin = starts()
    with pytest.raises(ValueError):
        e.paths(origin, {})
    with pytest.raises(ValueError):
        e.paths(origin, dict.fromkeys(e.PLAYERS, [["00"] * 120] * 7))
    for codes in (["00"] * 119, ["04"] * 120, ["XX"] * 120):
        with pytest.raises(ValueError):
            e.apply(origin, 0, codes)
    for stage in (-1, 8, False):
        with pytest.raises(ValueError):
            e.queries(origin, origin, stage, "league")
        with pytest.raises(ValueError):
            e.apply(origin, stage, ["11"] * 120)
    with pytest.raises(ValueError):
        e.queries(origin, origin, 0, "ghost")
