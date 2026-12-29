"""Stable and unstable poses, plateaus and disconnected contact intervals."""

import numpy as np
import pytest

from nanollm.workshop import tooth_change as q


def test_roots_and_connectivity():
    x = np.linspace(-0.25, 0.25, 11)
    x[5] = 0
    field = np.zeros((11, 8))
    field[:, 7] = 1
    field[:, 5] = [4, -1, -1, 3, -1, 0, 4, 2, 0, -1, 2]
    shape = q.landscape(x, field, 0, 1)
    assert shape["brackets"] == [
        (0, 1, True),
        (2, 3, False),
        (3, 4, True),
        (4, 6, False),
        (7, 9, True),
        (9, 10, False),
    ]
    field[2, 7] = 0.4
    field[10, 0] = 22.0
    partial = q.landscape(x, field, 0, 1)
    assert partial["bounds"] == [3, 9]
    assert partial["brackets"] == shape["brackets"][2:5]
    field[9, 5] = 0
    with pytest.raises(ValueError, match="Nonisolated"):
        q.landscape(x, field, 0, 1)
    field[5, 0] = 25
    assert q.landscape(x, field, 0, 1) is None
    with pytest.raises(ValueError, match="profile"):
        q.landscape(x, field[:-1], 0, 1)


def test_scope():
    pat, cases = q.selection()
    assert pat == "3010100233132320"
    assert [(c["site"], c["index"]) for c in cases] == [(8, 234), (8, 214), (9, 250), (9, 231)]
    assert q.changed(pat, 8, 2) == "3010100223132320"
    with pytest.raises(ValueError):
        q.changed(pat, 5, 9)


def test_both_directions():
    class Harmonic:
        follower = type("Body", (), {"period": 0.5})

        def poses(self, turn, register, d, h):
            return register - 5

        def contacts(self, lag):
            z = np.zeros((len(lag), 8))
            z[:, 5] = -40 * lag
            z[:, 0] = 10 * lag**2
            z[:, 7] = 0.92
            return z

    for sign in (-1, 1):
        outcomes = q.scan_one(Harmonic(), 0.0, sign)
        for r in outcomes.values():
            expected = q.t.torque(sign) / (40 * q.t.TORQUE)
            assert r["selected"]["lag"] == pytest.approx(expected, abs=1e-10)
            (root,) = r["roots"]
            assert root["stable"] and root["lag"] == pytest.approx(expected)
        assert q.audit.inspect(outcomes, sign)["5601"]["stable"] == 1
