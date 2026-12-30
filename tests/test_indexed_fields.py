"""Check flat site packing, all four digits and both angle orders."""

import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import indexed_fields as m


def sample():
    base = np.zeros((m.SLAB, m.LAGS, 8))
    base[:, :, 6:] = 1000
    where = np.array([[0, 5, 3], [0, 15, 3], [13, 5, 0]], dtype="<i4")
    patch = np.broadcast_to(np.arange(1.0, 5.0)[None, :, None], (3, 4, 8)).copy()
    return base, where, patch


def test_sparse_footprint_and_minima():
    arrays = sample()
    m.validate(arrays)
    for a in range(4):
        for b in range(4):
            name = "0" * 5 + str(a) + "0" * 9 + str(b)
            y = m.assemble(arrays, 0, name)
            assert np.all(y[3, :6] == a + b + 2)
            assert np.all(y[3, 6:] == 1 + min(a, b))
            assert np.all(m.assemble(arrays, 13, name)[0] == a + 1)
            assert np.all(m.assemble(arrays, 14, name)[:, 6:] == 1000)
    with pytest.raises(ValueError):
        m.assemble(arrays, -1, name)
    with pytest.raises(ValueError):
        m.assemble(arrays, 0, "4" * 16)


def test_reject_overlaps_and_infinite_values():
    for key, value in ((0, [0, 15, 3]), (1, [0, 3, 0]), (2, [0, 16, 0]), (2, [13, 5, 701])):
        x = sample()
        x[1][key] = value
        with pytest.raises(ValueError):
            m.validate(x)
    x = sample()
    x[2][0, :, 7] = 1000
    with pytest.raises(ValueError):
        m.validate(x)
    x = sample()
    x[0][0, 3, 0] = np.nan
    with pytest.raises(ValueError):
        m.validate(x)
    for i in (-1, True, 64):
        with pytest.raises(ValueError):
            m.valid(i)


def test_split_contacts():
    if not m.motion.REPORT.exists():
        pytest.skip("Needs the measured motion table")
    cfg = m.spec()
    assert len(cfg["control"]) == 9 and m.Q * 16 == 4096
    base, loc, patch = m.layer(73, False)
    assert base.shape == (701, 8) and patch.shape == (len(loc), 4, 8)
    assert len(loc) > 0
    for x, y in zip((base, loc, patch), m.layer(73, True), strict=True):
        np.testing.assert_array_equal(x, y)
    name = cfg["control"][6]
    values = m.assemble((np.stack([base] * m.SLAB), loc, patch), 73 % m.SLAB, name)
    mesh, _ = m.p.assembly(name)
    direct = mesh.contacts(m.t.coordinates(mesh, 73 / m.Q, m.t.lag_grid()))
    np.testing.assert_allclose(values, direct, rtol=1e-8, atol=1e-8)


def test_released_digest():
    if not m.REPORT.exists():
        pytest.skip("Awaiting both contact traversals")
    result = json.loads(Path(m.REPORT).read_bytes())
    assert result["checked"] == 64 * 701 and result["shape"] == [4096, 701, 8]
    assert len(result["blocks"]) == 64 and max(result["maximum_scaled_error"]) <= 1e-8
    assert result["rules"] == m.PIN
