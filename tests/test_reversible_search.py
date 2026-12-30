"""Keep the fine-grid parents, repeat selection and independent count bound."""

import pytest

from nanollm.workshop import reversible_search as s


def test_spec():
    cfg = s.config()
    assert s.old.picks(cfg["original"])["library"] == cfg["angular"]
    assert len(s.old.blocked()) == 17619
    with pytest.raises(ValueError):
        s.nominations("0" * 64)


def test_reproduce_nominations():
    if not s.PLAN.exists():
        pytest.skip("Reversible teeth have not been nominated")
    report = s.nominations(s.digest(s.PLAN))
    assert s.choose(True, 0) == report
