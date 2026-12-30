"""A few large gains can outweigh many small losses."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import repair_effects as a
from atompile.fetch import digest


def test_weighting():
    diff = np.array([[-100, 3, 10, 4]] * 3, dtype=np.int64) * a.game.c.DENOM
    result = a.describe(diff, 1, 2)
    assert result["mean"] == -20.75 and result["median"] == 3.5
    assert result["gain"] == 100 and result["loss"] == pytest.approx(17 / 3)
    assert result["better"] == 1 and result["worse"] == 3
    assert result["largest_gain_id"] == 0 and result["largest_loss_id"] == 2
    assert result["omit_favorable_questions"] == 1 and result["omit_best_site"] == 7
    assert result["site_better"] == result["site_worse"] == 1
    assert a.describe(-np.abs(diff), 1, 2)["omit_favorable_questions"] is None
    assert a.describe(np.zeros_like(diff), 1, 2)["omit_favorable_questions"] == 0
    with pytest.raises(ValueError):
        a.describe(diff, 1, 3)
    with pytest.raises(ValueError):
        a.describe(diff[:2], 1, 2)


def test_harm():
    t = np.zeros((4, 49, 8), dtype=np.int64)
    t[:, 0, 1] = 10
    t[0, 1, 6] = 15
    t[1, 2, 7] = 16
    before = np.array([1] * 4)
    chosen = np.array([[2] * 4] * 3)
    result = a.effects(t, before, chosen, 2, 2)
    assert result["paired"]["equal"] == 2
    assert all(u["rescued"] == u["introduced"] == 1 for u in result["seeds"].values())
    assert a.loads(t, 2)["ties"] == 4 * 49 - 6
    chosen[0, 0] = -1
    with pytest.raises(ValueError):
        a.effects(t, before, chosen, 2, 2)


def test_evidence():
    p = Path("reports/repair-effects.json")
    if not p.is_file():
        pytest.skip("Awaiting recorded effects")
    doc = json.loads(p.read_bytes())
    assert doc["analysis"] == digest(Path(a.__file__))
    assert doc["hardest"]["answers"] == 50176
    values = doc["relative_to_additive"]
    assert len(values) == 6
    for key, report in values.items():
        mode, role = key.split("/")
        fit = Path("reports") / f"one-tooth-fit-{mode}.json"
        assert doc["fits"][mode] == digest(fit)
        metric = json.loads(fit.read_bytes())["training_metrics"]
        for seed, stats in report["seeds"].items():
            goal = metric[role + "-" + seed]["worst"]
            base = json.loads(Path("reports/one-tooth-training.json").read_bytes())["controls"][
                "additive"
            ]["worst"]
            assert stats["mean"] == pytest.approx(goal - base, abs=1e-9)
