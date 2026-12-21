"""Commit choices from the estimates without loading labels from the referee."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def fit(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("scan_fit")


def test_synthetic_reward_access(fit, monkeypatch):
    calls = []

    class Screen:
        def predict(self, x):
            calls.append(x)
            y = np.zeros((1, 75, 4))
            y[0, 3] = [1, 0.2, 0.7, 0]
            return y > 0, y

    monkeypatch.setattr(fit.ta, "SIZES", dict.fromkeys(fit.ta.ROLES, 1))
    labels, stats = fit.schedule(Screen(), {k: ([k], []) for k in fit.ta.ROLES})
    assert calls == [["train"], ["play"]]
    for key in fit.STAGES:
        assert stats[key]["grades"] == 300 and stats[key]["passes"] == 3
        assert stats[key]["complete"] == 0
        assert labels[key].utility[0, 3].item() == pytest.approx(0.75 * 1.9 / 4)


def test_unchanged_training_budget(fit):
    cfg = fit.settings()
    entry = {
        key: dict(
            curve=[dict(epoch=i + 1, updates=50, duels=n, train_delivery=0.7) for i in range(8)]
        )
        for key, n in (("train", 0), ("play", 76800))
    }
    stats = dict.fromkeys(map(str, cfg["seeds"]), entry)
    assert fit.budget(stats, cfg) == dict(updates=2400, duels=1843200)
    stats["617"]["play"]["curve"][0]["duels"] -= 1
    with pytest.raises(ValueError):
        fit.budget(stats, cfg)


def test_whole_request_panels(fit):
    decisions = {x: np.array([1, 7]) for x in map(str, range(18))}
    request = dict(test=(None, ["a", "b"]))
    rows = list(fit.seal({"test": decisions}, request))
    assert [q["id"] for q in rows] == ["a", "b"]
    assert rows[0]["1"] == fit.ta.CODES[1] and rows[1]["13"] == fit.ta.CODES[7]
    decisions["14"][1] = 75
    with pytest.raises(ValueError):
        list(fit.seal({"test": decisions}, request))
    decisions.pop("14")
    with pytest.raises(ValueError):
        list(fit.seal({"test": decisions}, request))
