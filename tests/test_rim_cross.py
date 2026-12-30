"""Check that changing one grid really changes only the requested factor."""

from itertools import product

import numpy as np
import pytest

from nanollm.workshop import rim_cross_scores as s

x = s.x


def metadata():
    return dict(total=592, stops=0, different=0, maximum_ticks=0)


def test_design_and_quadrature():
    plan = x.identity()
    assert len(set(map(tuple, plan["locations"]))) == 128
    assert len(set(plan["loads"]["train"] + plan["loads"]["test"])) == 74
    for i in range(128):
        points = x.controls(i)
        assert {j % 4 for j in points} == {0, 1, 2, 3}
        assert all(0 <= j < 1024 for j in points)
    with pytest.raises(ValueError):
        x.location(128)
    with pytest.raises(ValueError):
        x.controls(-1)


@pytest.mark.parametrize("site", [0, 89])
def test_previous_requires_signs(site):
    part = x.PARTS[site // 64]
    ticks = np.arange(1, 1 + np.prod(x.SHAPE), dtype="<i4").reshape(x.SHAPE)
    selected = ticks[:, ::4, :38] if site < 64 else ticks[:, 1::2, 38:]
    panel = {w: row.copy() for w, row in zip(x.WORDS, selected, strict=True)}
    assert s.previous(ticks, site, panel) == 2 * len(s.tables.LOADS[part]) * s.tables.ANGLES[part]
    panel[x.WORDS[1]][-1, -1] *= -1
    with pytest.raises(ValueError, match="signed"):
        s.previous(ticks, site, panel)


def test_repeated_digests(tmp_path):
    ticks = np.zeros(x.SHAPE, dtype="<i4")
    raw = ticks.tobytes()
    meta = x.receipt(8, raw, metadata())
    grid, check, proof = x.paths(tmp_path, 8)
    grid.write_bytes(raw)
    check.write_bytes(x.a.WRITE(meta))
    x.read(tmp_path, 8, repeated=False)
    with pytest.raises(ValueError):
        x.read(tmp_path, 8, repeated=True)
    proof.write_bytes(check.read_bytes())
    assert x.read(tmp_path, 8, repeated=True)[1] == meta
    grid.write_bytes(b"x" + raw[1:])
    with pytest.raises(ValueError, match="Different"):
        x.read(tmp_path, 8, repeated=True)
    with pytest.raises(ValueError):
        x.receipt(8, raw[:-4], metadata())
    with pytest.raises(ValueError):
        x.validate(dict(metadata(), maximum_ticks=1))


def test_stops_and_clipping():
    grid = np.zeros(x.SHAPE, dtype="<i4")
    grid[0, ::4, 7] = s.c.MIN
    grid[1, 1::4, 38] = -s.c.CLIP - 1
    grid[1, 2::4, 38] = s.c.CLIP
    grid[1, 3::4, 38] = -17
    entry = s.reduce_site(grid, x.receipt(1, grid.tobytes(), metadata()))
    sums, missed, clipped = s.verified(entry, 1)
    assert missed.sum() == missed[0, 0, 7] == 256
    assert clipped.sum() == clipped[1, 1, 38] == 256
    assert sums[0, 0, 7] == 256 * s.c.MISS**2
    assert sums[1, 1, 38] == sums[1, 2, 38] == 256 * s.c.CLIP**2
    assert sums[1, 3, 38] == 256 * 17**2
    entry["sums"][1][1][38] -= 1
    with pytest.raises(ValueError, match="Invalid"):
        s.verified(entry, 1)


def test_phase_combinations_and_maximum_order():
    all_costs = np.zeros((128, *s.SHAPE), dtype=np.int64)
    # Each shift moves the worst installation. Combine the signed-load costs first.
    all_costs[64, 1, 1, 39] = 2 * s.c.DENOM
    all_costs[65, 1, 3, 39] = 6 * s.c.DENOM
    all_costs[0, 0, 0, 37] = 42 * s.c.DENOM
    arrays = (all_costs, np.zeros_like(all_costs), np.zeros_like(all_costs))
    for placement, loads, angles in product(x.PARTS, x.PARTS, s.PHASES):
        result = s.cell(arrays, placement, loads, angles)
        if placement == loads == "test":
            assert result["gap"] == dict(train=0, test=3, p1=2, p2=0, p3=6, all=1.5)[angles]
            if angles == "test":
                assert result["edited"]["witness"]["site"] == 1
                assert result["edited"]["witness"]["torque"] == -719
        elif placement == loads == "train":
            assert result["gap"] == dict(train=-42, test=0, p1=0, p2=0, p3=0, all=-10.5)[angles]
        else:
            assert result["gap"] == 0


def test_large_sums_do_not_wrap():
    arr = np.full((64, 38), 1024 * s.c.MISS**2, dtype=np.int64)
    row = s.score(arr, np.full_like(arr, 1024), np.zeros_like(arr), "train", "train", "all")
    assert row["mean"] == row["worst"] == 6000**2
    assert row["mean_ticks_sum"] > np.iinfo(np.int64).max


def test_average_over_changes_with_interaction():
    cells = {}
    for a, b, c in product((0, 1), repeat=3):
        val = a + 4 * b - 2 * c + 6 * b * c
        n = 256 * (1 + c)
        cells[(x.PARTS[a], x.PARTS[b], x.PARTS[c])] = dict(n=n, gap_ticks=n * val * 10**6)
    report = s.changes(cells, "gap")
    assert report["average"] == dict(placement=1, loads=7, angles=1)
    assert len(report["orders"]) == 6
    assert report["net"] == 9
    assert all(sum(step["change"] for step in order) == 9 for order in report["orders"])


@pytest.mark.skipif(not s.RESULT.is_file(), reason="Waiting for the crossed measurements")
def test_published():
    doc = s.check()
    assert len(doc["cells"]) == 24
    assert doc["contacts"] == 19_398_656
    assert doc["reproduced"] == 3_604_480
    assert doc["direct"]["total"] == 75_776
