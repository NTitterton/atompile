"""Pure geometric bounds and the protocol accompanying all 1,504 questions."""

import pytest

from nanollm.workshop import pattern_inputs as a


def test_registered():
    assert a.settings()["version"] == "whole-pattern-1"
    assert a.game.PILOT[:2] == tuple(a.settings()["base_milliangstrom"])


def test_radial_scope():
    result = a.bounds()
    assert result["widths"] == {"3": 236, "4": 276}
    assert result["core_lower_A"] > 15.45 > result["cutoff_A"]


def test_ledger():
    data = a.restore(a.digest(a.PLAN))
    assert len(data["nearest"]) == 480
    assert len(data["drift_ids"]) == 17619
    assert len(data["tasks"]["train"]["signed"]) == 38
    assert len(data["tasks"]["test"]["signed"]) == 36
    with pytest.raises(ValueError, match="receipt"):
        a.restore("0" * 64)
