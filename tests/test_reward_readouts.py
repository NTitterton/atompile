"""Match earlier score pooling exactly, even when probabilities are close."""

import numpy as np
import pytest

from atompile import reward_choices as p
from atompile.fetch import digest


def test_existing_score_table():
    ref = p.d.read(p.p.PRED, digest(p.p.PRED), p.p.LIMIT)
    archive = p.d.read(p.p.RAW, ref["archive"], p.decoder.LIMIT, packed=True)
    bank = p.decoder.unpack(archive, "test")
    # Substitute the old branches in a control test of the new pooling code only.
    values = {key: bank[key.replace("coarse_", "").replace("fine_", "")] for key in p.PLAYERS}
    prob, agreement = p.decisions(values)
    for name in p.MODEL:
        tag = name.split("_")[-1]
        assert prob[name] == ref["probabilities"]["test"]["designer"][tag]
        assert 0 <= agreement[name] <= 480
    assert len(values) == 19 and len(prob) == 6
    with pytest.raises(ValueError):
        p.decisions(bank)


def test_cancel_current_control(monkeypatch):
    monkeypatch.setattr(p.r, "M", 2)
    rng = np.random.default_rng(320)
    baseline = rng.integers(-5, 5, (2, 32)).astype(np.float32)
    table = {k: baseline.copy() for k in p.PLAYERS}
    for seed in p.p.SEEDS:
        table[f"designer-fine_league-{seed}"][0, 11] += 10
    forecasts, agree = p.decisions(table)
    assert p.decoder.winner(forecasts["fine_league"][0]) == 5
    assert agree["fine_league"] == 2
    assert p.decoder.winner(forecasts["coarse_league"][0]) == 0
    assert forecasts["supervised"][1] == [p.p.SCALE // 16] * 16


def test_unique_launches():
    draws = p.p.design(p.r.settings()["sources"][str(p.d.PLAN)])["test"]
    choices = {k: ["00"] * len(draws) for k in p.r.METHODS}
    choices["fine_league"][0] = "01"
    commands = p.measurement(draws, choices)
    assert commands["unique"] == 481 and commands["launches"] == 482 * 1280
    assert commands["multiplicity"]["1"] == 479 and commands["multiplicity"]["2"] == 1
    choices["zero"].pop()
    with pytest.raises(ValueError):
        p.measurement(draws, choices)


def test_registered_actions():
    if not p.REPORT.exists():
        pytest.skip("Awaiting forecasts on the new questions")
    decision = p.locked(digest(p.REPORT))
    assert decision["readouts"] == 291840
    assert decision["identical"]["fine_league"] == 480
    assert len(decision["choices"]) == 8
