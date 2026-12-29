"""A static torsional fixture on the three frozen H16 bodies.

Both ends of one gear are clamped. All forces are from the same LAMMPS
AIREBO build. The bond graph is used for numerical preconditioning only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from nanollm.gears import parts, stationary
from nanollm.geometry import Atoms
from nanollm.lammps import POTENTIAL_SHA256, Simulator
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.workshop import body_cuts

PIN = "050e72ed3d8c20e2fa64ad77db7eec32d9c5752c01a9659b5300807b2693f1bc"
DESIGNS = Path("reports/body-search.json")
CASES = ("reference", "ring", "selected")
ANGLES = (0.0, -0.1, 0.1, -0.2, 0.2)
TARGET = 0.0005
LIMIT = 1200


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def torque(x, f):
    return float(np.sum(x[:, 0] * f[:, 1] - x[:, 1] * f[:, 0]))


def fixture(rotor):
    z = rotor.atoms.numbers
    x = rotor.atoms.xyz
    r = body_cuts.radii(x)
    hub = r <= 10.0
    rim = r >= 40.0
    if not (hub.any() and rim.any() and (~hub & ~rim).any()):
        raise ValueError("Missing region in fixture")
    # The two LAMMPS groups are merely the hub and rest of this one part.
    # All atoms interact, even across the bookkeeping boundary.
    order = np.r_[np.flatnonzero(hub), np.flatnonzero(~hub)]
    inverse = np.argsort(order)
    return z[order], x[order], inverse[rotor.bonds], hub[order], rim[order]


def initial(x, hub, rim, degrees):
    if degrees not in ANGLES:
        raise ValueError("Unknown twist")
    out = x.copy()
    out[rim] = parts.rotate(x[rim], math.radians(degrees))
    if not np.array_equal(out[hub], x[hub]):
        raise ValueError("Moved a hub site")
    return out


def contacts(z, x, bonds):
    """Count original bonds outside reactive range and additional close neighbors."""
    n = len(z)
    u, v = cKDTree(x).query_pairs(2.0, output_type="ndarray").T
    h = (z == 1).astype(int)
    d = np.linalg.norm(x[u] - x[v], axis=1)
    inside = d < np.array([2.0, 1.8, 1.7])[h[u] + h[v]]
    actual = n * u[inside] + v[inside]
    a, b = np.sort(bonds, axis=1).T
    original = n * a + b
    lost = np.setdiff1d(original, actual)
    extra = np.setdiff1d(actual, original)
    i, j = extra // n, extra % n
    kind = h[i] + h[j]
    length = np.linalg.norm(x[i] - x[j], axis=1)
    return dict(
        lost_bonds=len(lost),
        extra_cc=int((kind == 0).sum()),
        extra_ch=int((kind == 1).sum()),
        extra_hh=int((kind == 2).sum()),
        inner=int((length < np.array([1.7, 1.3, 1.1])[kind]).sum()),
        longest_bond_A=float(np.max(np.linalg.norm(x[a] - x[b], axis=1))),
    )


def check_state(sim, path, z, y, hub):
    n = int(hub.sum())
    if not np.all(hub[:n]):
        raise ValueError("Unexpected atom order")
    halves = (Atoms(z[:n], y[:n]), Atoms(z[n:], y[n:]))
    return stationary.forces(sim, halves, path=path)


def pose(sim, path, fixture, change, angle):
    z, x, bonds, hub, rim = fixture
    start = initial(x, hub, rim, angle)
    mask = hub | rim
    with check_state(sim, path, z, start, hub) as lib:
        if lib.version != 20250722:
            raise ValueError("Check LAMMPS build")
        stats, y, force, hist = stationary.solve(
            lib.compute, start, mask, change, limit=LIMIT, target=TARGET
        )
    with check_state(sim, path, z, y, hub) as lib:
        energy, repeat = lib.compute(y)
    fdelta = float(np.max(np.abs(force - repeat)))
    edelta = abs(float(energy) - float(hist[:, 0].min()))
    if not np.array_equal(y[mask], start[mask]) or max(fdelta, edelta) > 2e-6:
        raise ValueError("Force check failed")
    # Elastic reaction needed to hold the chosen angle, dU/dtheta.
    holding = -torque(y[rim], repeat[rim])
    balance = abs(torque(y, repeat))
    net_force = float(np.linalg.norm(np.sum(repeat, axis=0)))
    before = contacts(z, start, bonds)
    after = contacts(z, y, bonds)
    residual = float(np.linalg.norm(repeat[~mask]))
    ok = bool(
        stats["converged"]
        and residual <= TARGET
        and balance <= 1e-5
        and net_force < 1e-6
        and all(q["lost_bonds"] == q["inner"] == 0 for q in (before, after))
    )
    return dict(
        angle_deg=angle,
        energy_eV=float(energy),
        holding_eV_per_rad=holding,
        holding_pN_nm=holding * EV_TO_PN_NM,
        hub_eV_per_rad=-torque(y[hub], repeat[hub]),
        torque_imbalance_eV_per_rad=balance,
        net_eV_A=net_force,
        mobile_norm_eV_A=residual,
        maximum_motion_A=float(np.max(np.linalg.norm(y - start, axis=1))),
        solver=stats,
        fresh_max_force_change_eV_A=fdelta,
        fresh_energy_change_eV=edelta,
        initial_contacts=before,
        final_contacts=after,
        valid=ok,
    )


def slopes(rows):
    if [r["angle_deg"] for r in rows] != list(ANGLES):
        raise ValueError("Missing or reordered angles")
    result = []
    for j in (1, 3):
        m, p = rows[j : j + 2]
        a = math.radians(p["angle_deg"])
        force = (p["holding_eV_per_rad"] - m["holding_eV_per_rad"]) / (2 * a)
        energy = math.fsum([p["energy_eV"], m["energy_eV"], -2 * rows[0]["energy_eV"]]) / a**2
        good = all(v["valid"] for v in (rows[0], m, p))
        result.append(
            dict(
                half_width_deg=p["angle_deg"],
                torque_eV_per_rad2=force,
                energy_eV_per_rad2=energy,
                valid=good,
                relative_difference=abs(energy - force) / abs(force) if force else None,
            )
        )
    return result


def run(path):
    sim = Simulator.local()
    if digest(DESIGNS) != PIN:
        raise ValueError("Wrong geometry report")
    report = json.loads(DESIGNS.read_bytes())
    result = {}
    supports = None
    for key in CASES:
        _, rotor = body_cuts.recover(report, key)
        fields = fixture(rotor)
        z, x, bonds, hub, rim = fields
        identity = [(z[sel].tobytes(), x[sel].tobytes()) for sel in (hub, rim)]
        if supports is not None and identity != supports:
            raise ValueError("Clamp geometry changed")
        supports = identity
        change = stationary.Transform(stationary.springs(x, bonds, [], hub | rim))
        records = []
        for angle in ANGLES:
            point = pose(sim, path, fields, change, angle)
            records.append(point)
            print(key, angle, point["solver"]["iterations"], point["valid"], flush=True)
        result[key] = dict(
            hub=int(hub.sum()),
            rim=int(rim.sum()),
            free=int((~(hub | rim)).sum()),
            points=records,
            stiffness=slopes(records),
        )
    return dict(
        version="body-twist-v1",
        search=PIN,
        CH_airebo=POTENTIAL_SHA256,
        library=digest(path),
        lammps=20250722,
        script=digest(Path(__file__)),
        target_eV_A=TARGET,
        max_iterations=LIMIT,
        results=result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=stationary.SHARED)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--record", type=Path)
    mode.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.record and args.record.exists():
        p.error("Choose an unused path")
    doc = run(args.library)
    if args.verify and doc != json.loads(args.verify.read_bytes()):
        raise ValueError("Different static measurements")
    if args.record:
        with args.record.open("x", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    for k, data in doc["results"].items():
        print(k, [v["torque_eV_per_rad2"] if v["valid"] else None for v in data["stiffness"]])


if __name__ == "__main__":
    main()
