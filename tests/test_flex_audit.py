"""Recover free-rim diagnostics with the original atom ordering and an independent field."""

import numpy as np
import pytest

from atompile import free_states as reader
from atompile import gear_states
from nanollm.workshop import body_cuts as c
from nanollm.workshop import sector_forces as f


@pytest.mark.parametrize("j", range(8))
def test_full_order(j):
    rotor = c.stock()[1].base
    z, x = rotor.atoms.numbers, rotor.atoms.xyz
    hub, field = reader.field(z, x, j)
    frame = f.Fixture.build(rotor, j)
    assert np.array_equal(hub[frame.order], frame.hub)
    np.testing.assert_allclose(field[frame.order], frame.load, rtol=0, atol=1e-15)
    y = x.copy()
    y[~hub] += 0.03 * field[~hub] / np.max(np.abs(field))
    force = -field * 500 / f.EV_TO_PN_NM
    order = frame.order
    d = f.diagnostics(frame, x[order], y[order], -4.0, force[order], 500)
    state = np.column_stack([y, force])
    actual = reader.compare(z, x, j, d, state, x)
    assert actual["hub"] == 1587
    assert actual["sites"] == 11274
    assert actual["residual_work_eV"] == pytest.approx(0, abs=1e-12)
    assert actual["work_eV"] == pytest.approx(actual["shift"] * 500 / f.EV_TO_PN_NM)
    assert actual["loaded"] == field.any(1).sum()
    assert actual["shift"] > 0
    with pytest.raises(ValueError, match="measurement"):
        reader.compare(z, x, j, dict(d, shift=0.0), state, x)
    state[hub, 0] += 0.01
    with pytest.raises(ValueError, match="hub"):
        reader.compare(z, x, j, d, state, x)
    with pytest.raises(ValueError, match="geometry|state"):
        reader.compare(z, x, j, d, y, x)
    with pytest.raises(ValueError, match="Invalid"):
        reader.field(z, x, j + 8)
    with pytest.raises(ValueError, match="Empty"):
        reader.field(z[hub], x[hub], j)


def test_binary_states(monkeypatch):
    import hashlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import flex_reference as r

    rotor = c.stock()[1].base
    frame = f.Fixture.build(rotor, 7)
    raw = r.rig.state_bytes(frame.order, frame.x, frame.load)
    sha = hashlib.sha256(raw).hexdigest()
    yf = gear_states.array(len(rotor.atoms), raw, sha)
    assert np.array_equal(yf[:, :3], rotor.atoms.xyz)
    assert np.array_equal(yf[frame.order, 3:], frame.load)
    with pytest.raises(ValueError, match="state"):
        gear_states.array(len(rotor.atoms), raw[::-1], sha)
