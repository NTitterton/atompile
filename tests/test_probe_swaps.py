"""No scores are needed to check the pairing and exact indexing of interventions."""

from types import SimpleNamespace

import pytest

from atompile import probe_swaps as p


def test_complete_cross():
    fake = [SimpleNamespace(draft=str(x.register), phases=2) for x in p.q.TEST]
    for d in range(4):
        order = [p.source(i, d) for i in range(p.ROWS)]
        assert sorted(order) == list(range(480))
        assert all(p.source(i, (-d) % 4) == j for j, i in enumerate(order))
        crossed = p.swap(fake, d)
        assert all(x is fake[i] for i, x in zip(order, crossed, strict=True))
    fake[-1].draft = "other"
    with pytest.raises(ValueError, match="draft"):
        p.swap(fake, 3)
    with pytest.raises(ValueError, match="placements"):
        p.swap(fake[:-1], 1)
    with pytest.raises(ValueError, match="Index"):
        p.source(0, True)
    with pytest.raises(ValueError, match="Index"):
        p.source(17, 4)


def test_factorial():
    grid = {d: [(i, p.source(i, d)) for i in range(480)] for d in range(4)}
    groups = p.contrasts(grid)
    assert len(groups) == 1440
    for h, item in enumerate(groups):
        i, k = divmod(h, 3)
        j = (i + 120 * (k + 1)) % 480
        assert item == dict(measurements=(i, j), placement=(j, i), together=(j, j))
    with pytest.raises(ValueError, match="unchanged"):
        p.assignments(grid, 0, 0)
    with pytest.raises(ValueError, match="complete"):
        p.contrasts({0: grid[0]})


def test_fixed_choices():
    a, b, c, d = p.FLAT
    shuffled = [d, c, b, a] * 120
    inventory = p.inventory(shuffled)
    assert inventory == dict(distinct=4, mode=a, frequency=120, digits=a, cuts=[[120] * 4] * 16)
    assert p.inventory(shuffled[::-1]) == inventory
    tail = "0" * 14
    sample = ["13" + tail, "31" + tail, "11" + tail] * 160
    assert p.inventory(sample)["digits"] == "11" + tail
    assert p.changes(sample, sample)["teeth"] == 0
    assert p.changes(sample, ["11" + tail] * 480) == dict(
        pairs=480, drawings=320, teeth=320, by_tooth=[160, 160] + [0] * 14
    )
    with pytest.raises(ValueError, match="sixteen"):
        p.inventory(shuffled[:-1] + ["x" * 16])
    with pytest.raises(ValueError, match="Incomplete"):
        p.anchors({"base": sample})
    with pytest.raises(ValueError, match="paired"):
        p.changes([a], [])
