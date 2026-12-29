"""Check experiment identity and the original single-sector tests."""

import pytest

from nanollm.workshop import shared_load as s


def test_settings():
    cfg = s.settings()
    assert cfg["layouts"] == ["opposite", "cross", "uniform", "four", "eight"]
    assert len(cfg["inputs"]) >= 12
    with pytest.raises(ValueError):
        s.validate(s.SPEC, "0" * 64)


@pytest.mark.skipif(not s.PLAN.exists(), reason="Waiting for paired free-rim projections")
def test_earlier_angular_results():
    p = s.check(s.digest(s.PLAN))
    for name in s.api.BODIES:
        designs = p["drawings"][name]
        assert len(p["sources"][name]) == 65
        assert len(designs["components"]) == 32
        assert all(len(designs[k]) == 8 for k in ("balanced", "unconstrained"))
        for label, n in s.api.CHOSEN.items():
            d = designs["layouts"][label]
            assert d["magnitude_pN"] <= 1e-5
            assert sum(i > 0 for i in d["shares"]) <= n
