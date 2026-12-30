"""The public reader always scores one physical load over a turn."""

import hashlib

import numpy as np
import pytest

from atompile import rim_angles as r


def example(k):
    entries = tuple((i % 16,) for i in range(256))
    a = np.tile(np.arange(4, dtype="<i4"), 256)[:, None] * 1000
    table = np.repeat(a, 36, axis=1)
    table[:, k] += 3000
    return r.c.Panel("test", entries, table)


def test_layout():
    names = r.METHODS
    assert len(set(names)) == len(names) == 28
    assert r.COUNTS["choices"] == {"test": 13440}
    assert r.COUNTS["panels"] == {"test": 65536}
    assert r.COUNTS["pairs"] == {"fixed": 262144}
    assert len(set(r.LOADS)) == 74
    assert r.WORDS == ("0" * 16, "3000000000033303")
    pin = hashlib.sha256(b"1").hexdigest()
    for i in range(256):
        row = r.index("settings", i, pin)
        assert row["start"] == 256 * i and row["phase"] == i % 8 and row["site"] == i // 8
        assert (row["span_mA"], row["axial_mA"], row["register"]) == r.g.placement("test", i // 8)[
            :3
        ]
    for i in range(128):
        row = r.index("mounts", i, pin)
        assert row["site"] == i and row["start"] == 2048 * i
        assert row["offset_site"] == i % 64 and row["grid"] == ("train", "test")[i // 64]
        assert row["loads"][37:40] == [-1150, 719, -719]
    for args in (
        ("other", 0, pin),
        ("settings", 256, pin),
        ("mounts", 128, pin),
        ("settings", 0, "x"),
    ):
        with pytest.raises(ValueError):
            r.index(*args)


def test_add_each_load_before_taking_the_worst():
    word = "0" * 16
    samples = {4: example(0), 6: example(1)}
    scores = r.score(samples, word, 0, set())
    assert scores["by_load"] == [4.5, 4.5] + [0] * 6
    assert scores["worst"] == 4.5
    assert scores["mean"] == 9 / 8
    assert scores["angles"] == 512 and scores["missed"] == scores["clipped"] == 0
    fail = r.score(samples, word, 0, {0})
    assert fail["unbalanced"] and fail["worst"] == 6000**2 + 4.5
    assert r.score(samples, word, 1, set())["worst"] == 0


def test_compare_design_grids():
    panels = {0: example(1), 2: example(4)}
    for period in (1, 4, 16):
        best = r.design(panels, 0, set(), period)
        assert best == dict(word="0" * 16, cost=2 * r.c.DENOM * 9, skipped=0)
    avoid = r.design(panels, 0, {0}, period=1)
    assert avoid["word"] == "1" * 16 and avoid["skipped"] == 1


@pytest.mark.parametrize("phases", [[], [-1], [8], [3, 3], [True]])
def test_invalid_selection(phases):
    with pytest.raises(ValueError):
        r.read(None, 0, phases)


def test_limits():
    with pytest.raises(ValueError):
        r.evidence(sha256="0" * 65)
    with pytest.raises(ValueError):
        r.choices(None, 480)
    with pytest.raises(ValueError):
        r.panel(None, 32, 0)
    with pytest.raises(ValueError):
        r.panel(None, 0, 8)
    with pytest.raises(ValueError):
        r.pair(None, 128)
    with pytest.raises(ValueError):
        r.design({}, 0, set())
    with pytest.raises(ValueError):
        r.design({0: example(0)}, 0, set(), 8)
    with pytest.raises(ValueError):
        r.score({4: example(0)}, "1" * 16, 15, set())
    with pytest.raises(ValueError):
        r.score({}, "1" * 16, 1, set())


def test_counts_and_stop_codes():
    sample = example(2)
    copy = sample.ticks.copy()
    copy[0, 0] = r.c.MIN
    copy[0, 1] = r.c.CLIP + 1
    changed = r.c.Panel("test", sample.sites, copy)
    obs = r.score({0: changed}, "0" * 16, 0, set())
    assert obs["missed"] == obs["clipped"] == 1
    assert obs["by_load"][:3] == [6000**2 / 256, 3000**2 / 256, 9]
