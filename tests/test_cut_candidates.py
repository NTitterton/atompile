"""Exercise ties, ranking, cyclic exclusions and complete hand-offs with artificial scores."""

import itertools

import pytest

from atompile import cut_candidates as study

s = study.s


def test_first_eligible_rotation():
    seq = ["1" * 16, "3" + "1" * 15, "0" + "1" * 15, "1" * 15 + "3", "1" * 15 + "0", "2" * 16]
    frozen = {study.cycle(seq[3])}
    blocked = {s.number(seq[0])}
    sample = study.accept(enumerate(seq), frozen, blocked, 2)
    assert sample["rows"] == [[seq[2], 2, 3], [seq[5], 5, 6]]
    assert sample["rejections"] == dict(balance=1, prior=2, repeat=1)
    assert sample["considered"] == 6
    assert frozen == {study.cycle(seq[1])}
    with pytest.raises(ValueError):
        study.accept(enumerate(seq), frozen, blocked, 3)
    for n in (-1, False, 0, study.COUNT + 1):
        with pytest.raises(ValueError):
            study.accept([], set(), set(), n)


def test_seeded_proposals():
    first = study.accept(study.random_words(), set(), set(), 100)
    assert first == study.accept(study.random_words(), set(), set(), 100)
    assert len({study.cycle(w) for w, _, _ in first["rows"]}) == 100
    assert all(v is None for w, v, r in first["rows"])


def number(passes):
    return s.Outcome((1 << passes) - 1, 0, "a" * 64).pack()


def setup(monkeypatch):
    monkeypatch.setattr(study, "COUNT", 6)
    monkeypatch.setattr(study, "KEEP", 3)
    names = [s.name(i) for i in [5, 1, 3, 4, 2, 6]]
    groups = {k: dict(rows=[[w, -i, i + 1] for i, w in enumerate(names)]) for k in study.ARMS}
    panel = dict(rules=study.PIN, arms=groups)
    # An apparent winner loses launches at 1.25 fs. The other two scored designs
    # tie on joint passes. The sum of both fine scores decides.
    runs = {
        k: dict(
            screen=[[w, number(n)] for w, n in zip(names, [94, 100, 98, 96, 96, 96], strict=True)],
            refine=[
                [names[1], number(102), number(93)],
                [names[2], number(96), number(99)],
                [names[4], number(96), number(98)],
            ],
        )
        for k in study.ARMS
    }
    return panel, runs, names


def test_arm_budgets_and_ties(monkeypatch):
    plan, runs, names = setup(monkeypatch)
    out = study.compare(plan, runs)
    assert out["launches"] == out["repeats"] == 128 * 12 * 3
    assert out["proposals"] == dict(
        neighbors=names[2], singles=names[2], random=names[2], neighbors_unfiltered=names[0]
    )
    assert out["unique"] == sorted([names[2], names[0]])
    for a in out["arms"].values():
        assert a["shortlist"] == [names[i] for i in (1, 2, 4)]
        assert a["first_prediction"]["joint"] == 94
        assert a["original_order"] == 3 and a["screen_position"] == 2
        assert a["refined"]["tied"] == 2
        assert a["refined"]["histogram"] == [[93, 1], [96, 2]]
        assert a["screen"]["passes"] == 580 and a["refined"]["passes"] == 285
        assert a["refined"]["best_seen"] == [[1, 93], [3, 96]]


@pytest.mark.parametrize(
    "problem", ["arm", "order", "fine", "duplicate", "mask", "changed", "rank", "incomplete"]
)
def test_inconsistent_predictions(monkeypatch, problem):
    plan, runs, names = setup(monkeypatch)
    arm = runs["singles"]
    if problem == "arm":
        del runs["neighbors"]
    elif problem == "order":
        arm["refine"].reverse()
    elif problem == "fine":
        arm["refine"][0].pop()
    elif problem == "duplicate":
        plan["arms"]["random"]["rows"][0][0] = names[1]
    elif problem == "mask":
        arm["screen"][2][1][0] = "z" * 32
    elif problem == "changed":
        arm["refine"][1][2] = number(104)
    elif problem == "rank":
        arm["screen"][0][1] = number(125)
    elif problem == "incomplete":
        arm["screen"].pop()
    with pytest.raises(ValueError):
        study.compare(plan, runs)


def test_plan_recipe():
    cfg = study.settings()
    assert cfg["brake_pN_nm"] == 925
    data = study.study.OFFSETS
    assert data["neighbors"] == study.m.LOCAL
    assert list(itertools.islice(study.random_words(), 2)) == list(
        itertools.islice(study.random_words(), 2)
    )
