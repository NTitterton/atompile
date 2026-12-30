"""Exact gains, foregone starts, drawing-level pairing and cohort separation."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import launch_results as g
from nanollm.workshop import launch_players as p


def outcome(x):
    return g.s.Outcome(x, 0, "0" * 64)


def test_swap_even_and_fallback():
    one = g.compare(0b111, 0b11110)
    assert one["gain"] == 1 and one["added"] == 2 and one["lost"] == 1
    assert one["by_type"] == [-1, 0, 0, 1, 1, 0, 0, 0]
    assert g.compare(3, 6)["gain"] == 0
    with pytest.raises(ValueError):
        g.compare(1 << 128, 0)
    word = "0" * 16
    samples = [outcome(3), outcome(1), outcome(6), outcome(0b1110)] + [outcome(3)] * 45
    picks = dict.fromkeys(g.c.SINGLE, 0)
    picks.update(ensemble=1, table=2)
    record = g.trials(word, samples, picks)
    stats = g.summary([record])
    assert stats["uniform"]["mean"] == pytest.approx(1 / 48)
    assert stats["uniform"]["mean_raw"] == 0
    assert stats["uniform"]["unchanged"] == 46
    assert stats["methods"]["table"]["mean"] == 1
    assert stats["methods"]["table"]["accepted_losses"] == 1
    assert stats["methods"]["ensemble"]["same"] == 1
    assert stats["seeds"]["league"]["mean_raw"] == -1
    assert stats["seeds"]["league"]["mean"] == 0
    assert stats["seeds"]["league"]["accepted_losses"] == 0
    picks["base"] = True
    with pytest.raises(ValueError):
        g.trials(word, samples, picks)


def test_estimate_per_draft():
    def row(x, y, z, table):
        return dict(
            methods={k: dict(gain=q) for k, q in zip("xyzt", (x, y, z, table), strict=True)}
        )

    draws = [row(3, 6, 0, 2), row(3, 1, 2, 2), row(0, 0, 0, 2), row(0, 1, 3, 1)]
    data = g.paired(draws, "xyz", "t")
    assert data["wins"] == 2 and data["losses"] == data["ties"] == 1
    assert data["sum_units"] == -2 and data["denominator"] == 12
    assert data["mean"] == pytest.approx(-1 / 6)
    assert not data["positive"]
    assert data["omit_one"] == pytest.approx([-5 / 9, 4 / 9])
    assert data == g.paired(draws, "xyz", "t")
    assert not g.paired(draws, "x", "x")["positive"]


def test_complete_synthetic_measurements():
    # Keep one constant in every record. These exercise the published drawings
    # and counts with no simulated or target-specific feedback.
    panel = json.loads(p.io.PLAN.read_bytes())
    table = g.g.prior(panel["train"], np.zeros((512, 48, 8), dtype=np.int64))
    start = {i: [outcome(1)] * (49 if i < 512 else 1) for i in range(656)}
    choices = {k: np.zeros((144, g.c.raw.width(k)), dtype=np.float32) for k in g.c.PLAYERS}
    picks, logp = g.c.propose(panel, dict(table=table), choices)
    note = dict(questions=144, picks=picks)
    answers = {i: [outcome(1)] * 48 for i in range(512, 656)}
    stats, detail = g.evaluate(panel, start, answers, note, logp)
    assert len(detail) == 144
    assert stats["test"]["requests"] == stats["primary"]["ties"] == 128
    assert stats["test"]["mean_initial"] == stats["example"]["mean_initial"] == 1
    assert stats["primary"]["mean"] == 0 and not stats["primary"]["positive"]
    assert stats["test"]["uniform"]["choices"] == 6144
    assert stats["test"]["best_ties"] == 128
    assert not any(row["unequal"] for row in stats["opponents"].values())
    assert stats["test"]["seeds"]["league"]["fraction_of_available"] is None
    answers[512] = answers[512][1:]
    with pytest.raises(ValueError):
        g.evaluate(panel, start, answers, note, logp)


def test_published_assessment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import grade_launches as script

    if not script.OUT.exists():
        pytest.skip("Before release")
    old = json.loads(script.OUT.read_bytes())
    assert old == script.grade(p.digest(p.PICKS), p.digest(p.io.OUT["answers"]), True, 0)
    assert old["test"]["requests"] == 128 and old["example"]["requests"] == 16
    assert old["primary"]["denominator"] == 384
    for x in [*old["test"]["methods"].values(), *old["test"]["seeds"].values()]:
        assert x["gain"] == x["accepted_new"] - x["accepted_losses"] == sum(x["accepted_by_type"])
        assert x["attempts"] == x["better"] + x["same"] + x["worse"]
