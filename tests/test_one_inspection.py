"""Inputs and strictly unobserved panels for single-start inspection."""

from pathlib import Path

import numpy as np
import pytest

from atompile import inspection_panels as group
from atompile import one_inspection as p
from atompile.fetch import digest


def test_registration():
    cfg = p.settings()
    assert digest(Path("reports/inspection-pilot.json")) == cfg["sources"][str(p.h.OUT)]
    assert p.TRAIN == 2560 and p.EVAL == 2048
    for k, v in (
        ("seed", 15),
        ("primary", ["league", "margin"]),
        ("training", [2560]),
        ("recheck", dict(cfg["recheck"], field_drafts=64)),
        ("group", 32),
        ("rules", dict(cfg["rules"], pooled=3)),
        ("optimizer", dict(cfg["optimizer"], batch=4)),
    ):
        with pytest.raises(ValueError):
            p.validate({**cfg, k: v})


def test_order_by_whole_draft():
    signatures = set()
    for name, n in (("teach", 4), ("game", 6)):
        for epoch in range(n):
            for seed in p.SEEDS:
                seq = p.order(seed, epoch, name)
                assert len(seq) == 160 and all(len(a) == 16 for a in seq)
                assert sorted(i for a in seq for i in a) == list(range(p.TRAIN))
                signatures.add(p.game.stamp(seq))
    assert len(signatures) == 30
    for k in [(0, 0, "game"), (p.SEEDS[0], 4, "teach"), (p.SEEDS[1], 5, "league")]:
        with pytest.raises(ValueError):
            p.order(*k)


def test_legal_blocks_and_prompt_groups():
    assert p.group(4, True) == slice(2048, 2560)
    assert p.group(3, False) == slice(1536, 2048)
    for x in [-1, 4, True]:
        with pytest.raises(ValueError):
            p.group(x, False)
    assert list(group.index(127)) == list(range(2032, 2048))
    with pytest.raises(ValueError):
        group.index(128)


def test_edit_set_excludes_cyclic_neighbors():
    w = "0312210130120232"
    before = np.array(p.game.spins(w), dtype=np.uint32)
    variants = p.game.edits(w)
    assert len(variants) == 49
    for v in variants:
        rotated = v[3:] + v[:3]
        assert p.game.near(before, p.screen.number(rotated))
        assert group.classes([rotated]) == group.classes([v])
    assert not p.game.near(before, p.screen.number("120" + w[3:]))
    assert p.game.near(before, p.screen.number("12" + w[2:]))
