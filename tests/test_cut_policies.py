"""Exact search probabilities and independent grading on synthetic labels."""

from copy import deepcopy
from fractions import Fraction
from random import Random

import pytest

from scripts.workshop import cut_walk as run

model, m = run.model, run.game


def inputs():
    board = m.catalog()
    names = sorted(board["gears"])
    rng = Random(1379)
    ranks = m.read("all-cuts-ranks", m.PINS["all-cuts-ranks"])["ranks"]
    forecasts = dict(
        names=names,
        signs=board["labels"],
        probabilities={
            k: [[rng.randint(0, 10) / 10 for _ in range(8)] for _ in names]
            for k in model.FORECASTERS
        },
    )
    return board, ranks, forecasts


def test_register():
    board, record = run.registration()
    assert record["groups"]["four"]["paths"] == 23394
    assert sum(q["paths"] for q in record["groups"].values()) == 249466
    assert len(record["players"]) == 16
    assert len(record["groups"]["four"]["trapped"]) == 2
    assert len(board["gears"]) == 196


def test_scales():
    u = model.UNIT
    assert model.units([0.0, 1, 0.12345678901, 0.00000000001] * 2) == [0, u, 12345678901, 1] * 2
    for x in ([0.0] * 7, [True] * 8, [-0.1] * 8, [1.3] * 8, [float("nan")] * 8, [1.1e-11] * 8):
        with pytest.raises(ValueError, match="probabilities"):
            model.units(x)


def test_forecasts():
    board, ranks, fore = inputs()
    tables = model.forecasts(board, fore, ranks)
    for x in tables["ranks"].values():
        assert set(x) == set(board["gears"])
        assert min(x.values()) == 0 and max(x.values()) == 78
    broken = deepcopy(fore)
    broken["names"].reverse()
    with pytest.raises(ValueError, match="order"):
        model.forecasts(board, broken, ranks)
    ranks["one"]["prior"]["order"].clear()
    with pytest.raises(ValueError, match="ranking"):
        model.forecasts(board, fore, ranks)


def test_feedback_direction():
    u = model.UNIT
    x = dict(estimate_udeg=[39000] * 8)
    prior = [u // 2] * 8

    def given(angle, v):
        return dict(estimate_udeg=[angle] * 8, passes=v * 8)

    def estimate(*tests):
        return Fraction(model.adjusted(prior, x, tests), u * 12 * 8)

    assert estimate() == Fraction(1, 2)
    assert estimate(given(38000, "1")) == Fraction(1, 2)
    assert estimate(given(40000, "0")) == Fraction(1, 2)
    assert estimate(given(41000, "1")) == Fraction(3, 4)
    assert estimate(given(38000, "0")) == Fraction(1, 4)
    assert estimate(given(39000, "1"), given(39000, "0")) == Fraction(1, 2)
    assert estimate(given(41000, "1"), given(38000, "0"), given(21000, "0")) == Fraction(3, 8)


def test_equal_next_action_probability():
    edges = {"a": "bc", "b": "ad", "c": "aef", "d": "b", "e": "c", "f": "c"}
    board = dict(gears={k: dict(neighbors=list(v)) for k, v in edges.items()}, swaps=3)
    ref = model.exact(board, dict(a=1, b=2, c=0, d=3, e=8, f=5), "a")
    assert ref["paths"] == 3 and ref["best"] == 8
    assert ref["expectation"] == [19, 4]
    assert ref["complete"] == [1, 4]
    assert ref["distribution"][3] == [1, 2]


def test_repeat_all_synthetic_episodes(monkeypatch):
    board, ranks, fore = inputs()
    tables = model.forecasts(board, fore, ranks)
    answers = {name: f"{i:08b}" for i, name in enumerate(board["gears"])}
    monkeypatch.setattr(m, "answer_key", lambda *_: answers)
    one = run.tournament(board, tables, None, False)
    two = run.tournament(board, tables, None, True)
    assert m.files.encode(one) == m.files.encode(two)
    d, moves, hashes = one
    assert len(hashes) == 16 and set(hashes) == set(model.PLAYERS)
    raw = run.payload(moves)
    assert {k: m.files.digest(v) for k, v in raw.items()} == hashes
    four = d["groups"]["four"]
    a, b = model.PRIMARY
    expected = four["players"][a]["best"] - four["players"][b]["best"]
    assert d["primary"]["gain"] == expected
    assert sum(r["feedback"]["gain"] for r in four["regions"]) == expected
    assert Fraction(*d["primary"]["mean"]) == Fraction(expected, 79)
    assert sum(d["primary"][k] for k in ("wins", "ties", "losses")) == 79
    for entry in d["groups"].values():
        ref = entry["reference"]
        assert all(ref["best"] >= q["best"] for q in entry["players"].values())
        assert all(
            sum(Fraction(*v) for v in x["distribution"]) == 1 for x in ref["by_start"].values()
        )


def test_write_once(tmp_path):
    f = tmp_path / "plan.json"
    pin = run.put(f, dict(test=0), True)
    assert run.put(f, dict(test=0), False) == pin
    for flag in (False, True):
        with pytest.raises(ValueError):
            run.put(f, dict(test=1), flag)


def test_plan_needs_no_forces(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "PLAN", tmp_path / "record.json")
    monkeypatch.setattr(m, "answer_key", lambda *_: pytest.fail("Unexpected force data"))
    monkeypatch.setattr(run.signs, "verify", lambda *_: pytest.fail("Unexpected sign results"))
    run.main(["plan", "--write"])
    run.main(["plan"])
    for args in (["grade"], ["plan", "--forces", "bad"], ["forecast", "--plan", "bad"]):
        with pytest.raises(SystemExit):
            run.main(args)
