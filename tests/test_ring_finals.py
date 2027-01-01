"""Replay older, independently measured controls through the Cold Ring scorer."""

from copy import deepcopy

import numpy as np
import pytest

from nanollm.workshop import ring_finals as runner

g, h, m = runner.score, runner.h, runner.m


def test_cold_starts_are_the_right_slots():
    values = np.zeros(128, bool)
    values[[2, 3, 4, 5, 6, 7, 15]] = True
    row = g.from_rest(values)
    assert row["count"] == 3 and row["other"] == 4
    assert row["forward"] == row["both"] == [0]
    assert row["reverse"] == [0, 1] and row["neither"] == list(range(2, 16))
    with pytest.raises(ValueError):
        g.from_rest(values[:-1])


def test_pair_requires_the_same_start():
    def item(z):
        return h.s.Outcome(z, 0, "a" * 64).pack()

    offers = dict.fromkeys(h.f.ARMS, "1" * 16)
    meta = dict(proposals=offers, arms={k: dict(shortlist=[w]) for k, w in offers.items()})
    rows = {
        k: dict(screen=[[w, item(3)]], refine=[[w, item(7), item(11)]]) for k, w in offers.items()
    }
    guesses = g.guesses(meta, rows)
    assert all(np.array_equal(q["20fs"], q["paired"]) for q in guesses.values())
    rows["cold"]["refine"].clear()
    with pytest.raises(ValueError):
        g.guesses(meta, rows)


@pytest.fixture(scope="module")
def earlier():
    previous, uniform = runner.historical()
    known = runner.search.load(runner.previous.OUT)
    archive = m.common.read(runner.previous.RAW, m.common.LIMIT)
    assert g.grade.matched(previous).sum() == 119
    assert g.grade.matched(uniform).sum() == 111
    return previous, uniform, known, archive


@pytest.mark.parametrize("shared", [True, False])
def test_actual_earlier_rows(earlier, monkeypatch, shared):
    previous, uniform, known, archive = earlier
    names = sorted(set(known["names"]) - {h.f.PREVIOUS})[: 1 if shared else 2]
    offers = dict(zip(h.f.ARMS, (names * 2)[:2], strict=True))
    stamp = dict(names=names, proposals=offers, drawings={w: known["drawings"][w] for w in names})
    rows = [r for r in archive if r["key"][2] in names]
    estimates = {
        key: {n: np.ones(128, bool) for n in ("20fs", *g.PANELS, "paired")} for key in offers
    }
    monkeypatch.setattr(runner, "historical", lambda: (previous, uniform))
    result = runner.evaluate(stamp, rows, estimates)
    assert result["primary"]["passed_reference"] == 119
    assert result["primary"]["name"] == offers["cold"]
    assert result["recorded"] == result["repeated"] == len(names) * 256
    assert not result["improved"]
    for w in names:
        assert result["results"][w]["passed"] == known["results"][w]["passed"]
        panel = result["results"][w]
        n = int(panel["passed"], 16).bit_count()
        assert n == panel["cold"]["count"] + panel["cold"]["other"]
        assert n == 119 + len(panel["previous"]["both"]["gained"]) - len(
            panel["previous"]["both"]["lost"]
        )
        assert panel["uniform"]["both"]["passed_reference"] == 111
    assert (
        result["cold_against_equal"]["both"]["passed_reference"]
        == int(known["results"][offers["equal"]]["passed"], 16).bit_count()
    )
    with pytest.raises(ValueError):
        runner.evaluate(stamp, rows[:-1], estimates)
    wrong = deepcopy(estimates)
    wrong["cold"]["paired"][0] = False
    with pytest.raises(ValueError):
        runner.evaluate(stamp, rows, wrong)
    if shared:
        same_counts = deepcopy(estimates)
        same_counts["cold"]["20fs"][0] = False
        same_counts["equal"]["20fs"][1] = False
        with pytest.raises(ValueError, match="Conflicting"):
            runner.evaluate(stamp, rows, same_counts)
        wrong["cold"]["5fs"][0] = False
        with pytest.raises(ValueError):
            runner.evaluate(stamp, rows, wrong)


def test_new_direct_control():
    if not h.SELECTION.is_file():
        pytest.skip("Awaiting direct candidates")
    stamp, _ = runner.prepare(runner.digest(h.SELECTION), False)
    assert all(z["mass_mDa"] == 115570736 for z in stamp["drawings"].values())


def test_released():
    if not g.OUT.is_file():
        pytest.skip("Awaiting two direct traversals")
    doc = runner.archive("check", None, runner.digest(h.SELECTION), None)
    assert doc["recorded"] == doc["repeated"] == 256 * len(doc["names"])
    assert doc["primary"]["name"] == doc["proposals"]["cold"]
    assert doc["improved"] == (doc["primary"]["passed_candidate"] > 119)
