"""Physical units, geometry and row identities in the portable two-gear reader."""

import hashlib
import math

import numpy as np
import pytest

from atompile import loaded_gears as g
from nanollm.workshop import mesh_archive as m


@pytest.fixture(scope="module")
def library():
    return {q["id"]: g.Body.from_row(q) for q in m.rotors().to_pylist()}


@pytest.mark.parametrize("turn,lag", [(0.0, 0.1), (1.375, -0.075), (15.9375, 0.22)])
@pytest.mark.parametrize("drawing", [*g.SUBMISSIONS, g.CONTROL])
def test_seat(library, drawing, turn, lag):
    ref = m.p.placed(drawing, turn, lag)
    frame = g.place(library, dict(turn=turn, drawing=drawing, initial_lag=lag))
    np.testing.assert_allclose(ref.positions(ref.zeros()), frame.initial, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(ref.hub, np.r_[frame.driver.hub, frame.follower.hub])
    assert len(frame.z) == (15792 if drawing == g.CONTROL else 13880)
    assert frame.bonds.max() < len(frame.z)
    assert frame.bonds[len(frame.driver.bonds) :].min() >= 4518


def test_calibration_identity(library):
    row = m.measurements("calibration").to_pylist()[0]
    cfg = m.lab.settings()
    obs = g.unpack(row, cfg)
    assert row["initial_input_pN_nm"] == pytest.approx(521.93348)
    assert row["final_input_pN_nm"] == pytest.approx(341.29519484)
    assert row["ideal_pN_nm"] == 462.5
    assert row["extra_cc"] and row["offset"] == 0
    assert g.identify(row) == "calibration"
    with pytest.raises(ValueError, match="labels"):
        g.unpack(dict(row, final_input_pN_nm=451.0), cfg)
    with pytest.raises(ValueError, match="reference"):
        g.identify(dict(row, key="000-p-0"))
    with pytest.raises(ValueError, match="seat"):
        g.place(library, dict(row, initial_lag=math.nan))
    with pytest.raises(ValueError, match="differ"):
        g.restore(
            library,
            row,
            obs,
            dict(key=row["key"], panel="practice", state_sha256=row["state_sha256"]),
        )


def test_unavailable():
    item = dict(
        drawing=g.SUBMISSIONS[1],
        turn=0.125,
        load_pN_nm=-925,
        sign=-1,
        stop="no rigid seat",
        state=None,
        rigid=dict(reason="no bracket", lag=None),
    )
    miss = dict(record=item, check=dict(stop=item["stop"]))
    row = g.describe("002-m-1", miss, m.lab.settings(), 14)
    assert row["status"] == "no seat" and row["offset"] is None and row["ideal_pN_nm"] == -462.5
    assert g.identify(row) == "practice"
    with pytest.raises(ValueError, match="position"):
        g.identify(dict(row, turn=0.1875))
    with pytest.raises(ValueError, match="position"):
        g.identify(dict(row, load_pN_nm=925))
    with pytest.raises(ValueError, match="No stored"):
        g.endpoint(None, row)


def test_roundtrip_pose(library):
    """Arbitrary static forces exercise binary layout, not a simulated equilibrium."""
    row = m.measurements("calibration").to_pylist()[0]
    frame = g.place(library, row)
    x = frame.initial
    f = np.arange(x.size).reshape(x.shape) * 1e-9
    a = g.mesh_state.evaluate(frame, x, f)
    q = dict(record=dict(final=a))
    raw = m.p.encode(x, f)
    sha = hashlib.sha256(raw).hexdigest()
    row.update(state_sha256=sha, energy_eV=0.25)
    data = dict(
        key=row["key"],
        state_sha256=sha,
        panel="calibration",
        positions_angstrom=x.tolist(),
        forces_eV_A=f.tolist(),
    )
    ep = g.restore(library, row, q, data)
    np.testing.assert_array_equal(ep.values[:, 3:], f)
    with pytest.raises(ValueError, match="Changed atom state"):
        g.restore(library, row, q, {**data, "positions_angstrom": f.tolist()})
    a["follower"]["total_pN_nm"] += 0.01
    with pytest.raises(ValueError, match="reaction"):
        g.restore(library, row, q, data)
    pytest.importorskip("ase")
    atoms = ep.ase()
    assert atoms.get_potential_energy() == 0.25
    assert len(atoms) == 15792 and not atoms.pbc.any()
    assert int(atoms.arrays["hub"].sum()) == 997 + 1587
    np.testing.assert_array_equal(atoms.arrays["initial"], x)
    np.testing.assert_array_equal(atoms.get_forces(), f)
    assert atoms.arrays["site"][4518] == 0 and atoms.arrays["component"][4518] == 1
