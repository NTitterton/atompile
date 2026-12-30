"""Protect the two-way comparison against ties and incorrect counts."""

from dataclasses import replace

import numpy as np
import pytest

from atompile import site_preference as s


def test_effects():
    a = np.arange(4)[:, None] * np.ones((1, 8))
    b = np.arange(8)[None, :] * np.ones((4, 1))
    for x, diff in ((a, 1), (b, -1), (0 * b, 0)):
        result = s.table(x)
        assert result["difference"] == pytest.approx(diff)
        assert result["different_site"]["pairs"] == 12
    assert s.table(a)["different_site"]["weaker"] == 6
    assert s.table(b)["different_site"]["stronger"] == 12
    assert s.table(b)["adjacent"]["stronger"] == 28
    assert s.table(a)["same_site"]["indifferent"] == 4
    assert s.table(-b)["extremes"]["weaker"] == 4
    x = (a - a.mean()) * (b - b.mean())
    assert s.table(x)["interaction"] == pytest.approx(1)
    assert s.table(a + b)["interaction"] == pytest.approx(0)
    with pytest.raises(ValueError):
        s.table(a[:, 1:])
    a[2, 1] = np.nan
    with pytest.raises(ValueError):
        s.table(a)


def test_neutral():
    tags = tuple(f" +600{i:03d}500{k:03d}?" for i in range(s.SITES) for k in s.LEVELS)
    panel = s.task.Catalog(tags, np.empty((0, s.task.WIDTH), dtype=np.int64))
    n = len(tags)
    raw = {k: np.zeros((n, v), dtype=np.float32).tolist() for k, v in s.q.READS.items()}
    result = s.evaluate(panel, raw)
    assert result["primary"] == pytest.approx(-1)
    assert result["readouts"] == 118064
    assert result["scores"]["prior"]["increasing"] == 157
    assert result["adaptation"][s.PRIMARY[1]]["variance"] == 0
    with pytest.raises(ValueError, match="position-major"):
        s.evaluate(replace(panel, labels=tags[::-1]), raw)
    raw["base"][0][0] = 0.1
    with pytest.raises(ValueError, match="Rounding"):
        s.evaluate(panel, raw)
