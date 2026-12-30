"""Check the exact motion tables and full atomic drawings against screening shortcuts."""

import numpy as np
import pytest

from nanollm.workshop import indexed_candidates as x

sim = x.sim


def test_reduced_grid_preserves_every_value():
    name = "0132233220112330"
    base = np.zeros((sim.src.SLAB, sim.src.LAGS, 8))
    base[:, :, 6:] = 99
    indices = np.array(
        [[0, 5, 0], [0, 7, 1], [1, 4, 2], [2, 4, 2], [16, 5, 5], [16, 9, 5], [48, 2, 660]],
        dtype=np.int32,
    )
    patch = np.arange(1.0, 1.0 + len(indices) * 4 * 8).reshape(len(indices), 4, 8) / 8
    blocks = ((base, indices, patch),) * sim.src.BLOCKS
    down = x.reduce_fields(blocks, 4, 5)
    assert all(len(c) == 4 for _, _, c in down.blocks)
    grid = down.prepare(name)
    full = sim.convert(sim.combine(blocks, name, 4, 5))
    np.testing.assert_array_equal(grid, full)
    assert not grid.flags.writeable
    assert x.reduce_fields(blocks, 1, 1).blocks is blocks
    with pytest.raises(ValueError):
        x.reduce_fields(blocks[:-1], 4, 5)


def test_moments_of_nonuniform_drawings():
    for name in (
        "0" * 16,
        "3" * 16,
        "0123" * 4,
        "0011100033101000",
        "0000000000100000",
        "0102311311003331",
    ):
        calc = x.properties(name)
        exact = x.params(name, rebuild=True)
        assert calc.ok
        assert calc.inertia == pytest.approx(x.p.assembly(name)[0].follower.inertia, abs=1e-6)
        np.testing.assert_allclose(x.params(name), exact, atol=1e-10, rtol=1e-14)
    with pytest.raises(ValueError):
        x.properties("3" * 15)
    with pytest.raises(ValueError):
        x.params("mask963")


def test_blocked_extreme():
    doc = x.m.s.read(sim.t.INVENTORY)
    i = doc["balance"]["combined"]["worst"]
    name = x.p.label(i)
    assert not x.properties(name).ok
    with pytest.raises(ValueError, match="Unbalanced"):
        x.params(name)
