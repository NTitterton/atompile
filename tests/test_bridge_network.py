"""The second pass uses the same carbon sites in a capped drawing where possible."""

import hashlib

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("ase")

from nanollm.workshop import two_bridges as m

b = m.rules
DIGEST = {
    16: "afee68bedc533a618a6ddcc51177e75e9adc6de117603f12131c87f4707bc98d",
    20: "1285fb56ce2599a4528470db0965daed085ea362e2c6e3e8baf224b2cb1a6d03",
    24: "90b889fbf61f8156d033b43160e682bcce80e946b2a328ea98b3783f62e15ccb",
}


@pytest.fixture(scope="module")
def parent():
    try:
        return m.bank()
    except FileNotFoundError as exc:
        pytest.skip(f"Machine assets missing: {exc.filename}")


def test_chain_topology():
    adj = [(3,), (2,), (1, 3), (2, 0)]
    assert m.is_path([0, 1, 2, 3], adj)
    assert not m.is_path([0, 1, 2], adj)
    assert not m.is_path([0, 1, 2, 3, 3], adj)
    adj = [(1,), (0,), (3, 4), (2, 4), (2, 3)]
    assert not m.is_path([0, 1, 2, 3, 4], adj)


def test_chain_and_carbon_positions(parent):
    f, old, _, _, _, keys = parent
    assert len(keys) == 4709
    assert (20, 96) in keys
    for key in [(10,), (31,)]:
        row = m.measure(key)
        assert row == m.measure(key, reverse=True)
        assert row["sites"] == m.model.cut.edge.stamp(b.edit(f, old, key))
    with pytest.raises(ValueError):
        m.measure((1, 2, 3))
    with pytest.raises(ValueError):
        m.measure(next(iter(b.forbidden(f))))


@pytest.mark.parametrize("level", b.LEVELS)
def test_enumeration(level, parent):
    f, old, *_ = parent
    z = b.matrix(f, level)
    assert hashlib.sha256(z.tobytes()).hexdigest() == DIGEST[level]
    assert not z.flags.writeable
    assert z.shape == (b.SIZES[level], 8)
    assert (z[:, 1:] > z[:, :-1]).all()
    # Base 97 encodes eight markers without overflow. All combinations must be unique.
    stride = 97 ** np.arange(7, -1, -1, dtype=np.int64)
    u = z @ stride
    assert np.all(u[:-1] < u[1:])
    n = np.array([-t[0] * len(t[1]) for t in f["chains"]], np.int8)
    assert np.all(n[z].sum(axis=1, dtype=np.int16) == level)
    for i in np.linspace(0, len(z) - 1, 21, dtype=int):
        ids = z[i].tolist()
        assert b.ids(f, level, b.action(ids)) == tuple(ids)
        assert len(b.edit(f, old, ids)) == len(old) + level
    with pytest.raises(ValueError):
        b.ids(f, level + 1, b.action(z[0].tolist()))
    with pytest.raises(ValueError):
        b.ids(f, level, b.action(z[0].tolist())[::-1])
