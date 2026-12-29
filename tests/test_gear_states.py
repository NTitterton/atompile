"""Verify assignment, orientation, signed torque and ASE field conversion."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from atompile import gear_states as s


def example():
    x = np.array([[0, 0, 0], [12, 0, 0], [47.0, 0, 0], [0, 50.0, 0]])
    y = x.copy()
    phi = math.radians(-0.025)
    co, sn = math.cos(phi), math.sin(phi)
    y[2:, :2] = y[2:, :2] @ np.array([[co, sn], [-sn, co]])
    f = np.zeros_like(y)
    f[3, 0] = 0.01
    f[1, 2] = 0.5
    torque = -0.5 * co
    rotor = dict(id="a", atomic_numbers=[6, 6, 6, 1], positions_angstrom=x.tolist())
    state = dict(body="a", index=0, positions_angstrom=y.tolist(), forces_eV_A=f.tolist())
    pin = hashlib.sha256(s.packed(state)).hexdigest()
    state["state_sha256"] = pin
    reading = dict(
        body="a",
        index=0,
        load_pN_nm=0.0,
        state_sha256=pin,
        angle_mdeg=-25,
        energy_eV=-3.25,
        max_departure_A=0.0,
        max_increment_A=np.max(np.linalg.norm(y - x, axis=1)),
        net_torque_eV_rad=abs(torque),
        net_force_eV_A=math.hypot(0.01, 0.5),
        mobile_norm_eV_A=0.5,
        holding_pN_nm=-torque * s.EV_TO_PN_NM,
        hub_pN_nm=0.0,
    )
    return rotor, reading, state


def test_local():
    rotor, row, pose = example()
    data = s.recover(rotor, row, pose)
    assert not data.flags.writeable
    found = s.compare(rotor, row, data)
    assert found["holding_pN_nm"] == pytest.approx(80.108824, abs=1e-5)
    assert found["angle_mdeg"] == pytest.approx(-25.0)
    assert (found["hub"], found["rim"], found["free"]) == (1, 2, 1)
    for changed, where in ((0, "clamps"), (2, "rigid"), (1, "measurement")):
        q = data.copy()
        q[changed, 0] += 5.0
        with pytest.raises(ValueError, match=where):
            s.compare(rotor, row, q)
    with pytest.raises(ValueError, match="initial"):
        s.compare(rotor, {**row, "index": 1}, data)
    same = {**row, "index": 1, "max_increment_A": 0.0}
    s.compare(rotor, same, data, data[:, :3], data[:, :3])


@pytest.mark.parametrize("change", [{"body": "b"}, {"index": True}, {"state_sha256": "a"}])
def test_mismatch(change):
    a, b, c = example()
    with pytest.raises(ValueError):
        s.recover(a, b, {**c, **change})
    c["forces_eV_A"][3][0] = -0.01
    with pytest.raises(ValueError, match="state"):
        s.recover(a, b, c)


def test_to_ase():
    pytest.importorskip("ase")
    a, b, c = example()
    cfg = s.ase(a, b, c)
    np.testing.assert_array_equal(cfg.get_positions(), c["positions_angstrom"])
    np.testing.assert_array_equal(cfg.get_forces(), c["forces_eV_A"])
    assert cfg.get_potential_energy() == b["energy_eV"]
    assert cfg.arrays["hub"].sum() == 1 and cfg.arrays["rim"].sum() == 2
    assert not cfg.pbc.any()
