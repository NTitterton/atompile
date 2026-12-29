"""Check H16 static coordinates and forces from local-rotor AtomPile tables.

The outer rim is rigid. At a clamped site the forces can be large even at
zero external torque. Every point stores only the bare AIREBO potential.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from .brake import EV_TO_PN_NM


def numbers_and_positions(rotor):
    z = np.asarray(rotor["atomic_numbers"])
    x = np.asarray(rotor["positions_angstrom"], dtype=np.float64)
    if (
        z.ndim != 1
        or not len(z)
        or z.dtype.kind not in "iu"
        or not np.isin(z, (1, 6)).all()
        or x.shape != (len(z), 3)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite hydrocarbon drawing")
    return z, x


def array(n, raw, expected):
    if (
        type(n) is not int
        or n <= 0
        or len(raw) != 48 * n
        or hashlib.sha256(raw).hexdigest() != expected
    ):
        raise ValueError("Changed atom state")
    result = np.frombuffer(raw, dtype="<f8").reshape(n, 6)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite pose")
    return result


def packed(state):
    positions = np.asarray(state["positions_angstrom"], dtype="<f8")
    forces = np.asarray(state["forces_eV_A"], dtype="<f8")
    if positions.shape != forces.shape or positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("Expected paired coordinates and forces")
    return np.column_stack((positions, forces)).astype("<f8", copy=False).tobytes()


def close(a, b, abs_tol=1e-8):
    if (
        not math.isfinite(a)
        or not math.isfinite(b)
        or not math.isclose(float(a), float(b), abs_tol=abs_tol, rel_tol=3e-11)
    ):
        raise ValueError("Different state measurement")


def compare(rotor, reading, yf, baseline=None, previous=None):
    """Rebuild angular and force measurements without optimizing or using LAMMPS."""
    z, x = numbers_and_positions(rotor)
    if yf.shape != (len(z), 6) or not np.isfinite(yf).all():
        raise ValueError("Invalid sample geometry")
    y, force = yf[:, :3], yf[:, 3:]
    radius = np.hypot(x[:, 0], x[:, 1])
    hub, rim = radius <= 10.0, radius >= 40.0
    free = ~(hub | rim)
    if not (hub.any() and rim.any() and free.any() and np.array_equal(x[hub], y[hub])):
        raise ValueError("Invalid clamps")
    # Least squares signed rotation around the z axis.
    a = x[rim, :2]
    b = y[rim, :2]
    phi = math.atan2(float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])), float(np.sum(a * b)))
    co, sn = math.cos(phi), math.sin(phi)
    test = np.column_stack((co * a[:, 0] - sn * a[:, 1], sn * a[:, 0] + co * a[:, 1], x[rim, 2]))
    if not np.allclose(test, y[rim], atol=2e-10, rtol=0):
        raise ValueError("Rim is not rigid")
    close(reading["angle_mdeg"], math.degrees(phi) * 1000, 1e-9)
    if (reading["index"] == 0) != (baseline is None) or (baseline is None) != (previous is None):
        raise ValueError("Need the initial equilibrium and previous state")
    if baseline is None:
        baseline = y
        previous = x
    for base, field in ((baseline, "max_departure_A"), (previous, "max_increment_A")):
        if base.shape != x.shape:
            raise ValueError("Different atom count")
        close(reading[field], np.linalg.norm(y - base, axis=1).max(), 2e-11)
    # Independently compute torques in the original local order.
    torque = np.cross(y, force)[:, 2]
    holding = -math.fsum(torque[rim]) * EV_TO_PN_NM
    support = -math.fsum(torque[hub]) * EV_TO_PN_NM
    close(reading["holding_pN_nm"], holding, 1e-7)
    close(reading["hub_pN_nm"], support, 1e-7)
    close(reading["net_torque_eV_rad"], abs(math.fsum(torque)), 1e-9)
    close(reading["net_force_eV_A"], np.linalg.norm([math.fsum(f) for f in force.T]), 1e-9)
    close(reading["mobile_norm_eV_A"], np.linalg.norm(force[free]), 1e-11)
    return dict(
        sites=len(z),
        hub=int(hub.sum()),
        rim=int(rim.sum()),
        free=int(free.sum()),
        angle_mdeg=math.degrees(phi) * 1000,
        applied_pN_nm=reading["load_pN_nm"],
        holding_pN_nm=holding,
        hub_pN_nm=support,
    )


def recover(rotor, reading, state):
    """Return a read-only N by 6 array with the same local order as the rotor."""
    z, _ = numbers_and_positions(rotor)
    if (
        rotor["id"] != reading["body"]
        or state["body"] != reading["body"]
        or type(reading["index"]) is not int
        or not 0 <= reading["index"] <= 8
        or type(state["index"]) is not int
        or state["index"] != reading["index"]
        or state["state_sha256"] != reading["state_sha256"]
    ):
        raise ValueError("Unpaired state and recording")
    return array(len(z), packed(state), reading["state_sha256"])


def ase(rotor, reading, state):
    """Provide the bare AIREBO result. Applied loads are recorded separately."""
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    data = recover(rotor, reading, state)
    out = Atoms(numbers=rotor["atomic_numbers"], positions=data[:, :3], pbc=False)
    out.set_masses(np.where(out.numbers == 1, 1.008, 12.011))
    out.new_array("site", np.arange(len(out), dtype=np.int32))
    pos = np.asarray(rotor["positions_angstrom"])
    r = np.hypot(pos[:, 0], pos[:, 1])
    out.new_array("hub", r <= 10)
    out.new_array("rim", r >= 40)
    out.info.update({k: reading[k] for k in ("body", "index", "load_pN_nm", "angle_mdeg")})
    out.calc = SinglePointCalculator(out, energy=reading["energy_eV"], forces=data[:, 3:])
    return out
