"""A physical tie is broken by physical order, independent of the price ranking."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import combination_ranks

    return combination_ranks


def test_order(lab):
    ranks = np.tile(np.array([3, 1, 2, 0]), (2, 16, 1))
    z = np.zeros((2, 64), np.float32)
    z[:, 3::4] = 1.0
    q = lab.choices(z, ranks)
    assert q["identical_words"] == 2 and q["identical_sites"] == 32
    assert q["cut_counts"] == [0, 0, 0, 32]
    z[1, 0] = 1.0
    alt = lab.choices(z, ranks)
    assert alt["rank_counts"] == [31, 0, 0, 1] and alt["tied_for_first"] == 1
    assert alt["identical_words"] == 1 and alt["decisions"] != q["decisions"]
    z[0, 1] = 3.0
    assert lab.choices(z, ranks)["minimum_margin"] == -2


def test_bad(lab):
    z = np.zeros((1, 64), np.float32)
    ranks = np.tile(np.arange(4), (1, 16, 1))
    for broken in (z.astype(float), z[:, :63], z + np.float32("nan")):
        with pytest.raises(ValueError):
            lab.choices(broken, ranks)
    ranks[0, 1, 2] = 0
    with pytest.raises(ValueError):
        lab.choices(z, ranks)


@pytest.mark.skipif(
    not Path("reports/combination-ranks.json").is_file(),
    reason="Awaiting comparison of training choices",
)
def test_records(lab):
    q = json.loads(lab.REPORT.read_bytes())
    for key, pin in q["training"].items():
        assert pin == digest(Path("reports") / f"combination-fit-{key}.json")
        assert len(q["orders"][key]) == 10
        for r in q["orders"][key].values():
            assert sum(r["rank_counts"]) == sum(r["cut_counts"]) == r["sites"] == 16384
            assert 0 <= r["identical_words"] <= 1024
    assert q["training"] == lab.PINS and q["feedback"] == lab.FEEDBACK
