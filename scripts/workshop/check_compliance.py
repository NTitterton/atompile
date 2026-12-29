"""Check released static states, with a separate LAMMPS evaluation in local atom order."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from atompile import gear_states as state
from nanollm.geometry import Atoms
from nanollm.mechanics import EV_TO_PN_NM

if __package__:
    from . import compliance as c
else:
    import compliance as c

MEASUREMENT = Path("reports/compliance.json")
LIGHTER = Path("reports/lighter-response.json")


def finite_difference(compute, y, rim):
    """Two symmetric energy differences, leaving interior sites in place."""

    def move(angle):
        trial = y.copy()
        x0, y0 = y[rim, :2].T
        co, sn = math.cos(angle), math.sin(angle)
        trial[rim, 0] = co * x0 - sn * y0
        trial[rim, 1] = sn * x0 + co * y0
        return compute(trial)[0]

    def derivative(h):
        de = move(h) - move(-h)
        return (de / (2 * h)) * EV_TO_PN_NM

    wide = derivative(1e-5)
    narrow = derivative(5e-6)
    return wide, narrow, (4 * narrow - wide) / 3


def check_endpoint(solver, path, part, reading, yf):
    x = part.atoms.xyz
    z = part.atoms.numbers
    y, force = yf[:, :3], yf[:, 3:]
    # Use the local finished order instead of putting the hub first.
    rim = np.hypot(x[:, 0], x[:, 1]) >= 40
    n = len(z) // 2
    pair = Atoms(z[:n], y[:n]), Atoms(z[n:], y[n:])
    with c.stationary.forces(solver, pair, path=path) as engine:
        if engine.version != c.VERSION:
            raise ValueError("Different solver")
        energy, measured = engine.compute(y)
        wide, narrow, fd = finite_difference(engine.compute, y, rim)
    de = abs(energy - reading["energy_eV"])
    df = float(np.max(np.abs(measured - force)))
    if max(de, df) > 2e-6:
        raise ValueError("Could not reproduce the force field")
    if c.initial.contacts(z, y, part.bonds) != reading["contacts"]:
        raise ValueError("Changed distance flags")
    return dict(
        energy_error_eV=de,
        force_error_eV_A=df,
        difference_pN_nm=[wide, narrow],
        extrapolated_pN_nm=fd,
        absolute_error_pN_nm=abs(fd - reading["holding_pN_nm"]),
    )


def budget(previous, r):
    """Check the potential drop after turning on the current load."""
    w = r["load_pN_nm"] / EV_TO_PN_NM
    start = previous["energy_eV"] - w * math.radians(previous["angle_mdeg"] / 1000)
    stop = r["energy_eV"] - w * math.radians(r["angle_mdeg"] / 1000)
    solver = r["solver"]
    if (
        max(abs(start - solver["initial_potential_eV"]), abs(start - stop - solver["drop_eV"]))
        > 5e-6
    ):
        raise ValueError("Discontinuous load path")
    return start - stop


def inventory(data, folder, lighter=False):
    """Require the scheduled drawings and a complete file set in each folder."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Unexpected directory")
    cfg, plan = c.inputs()
    if lighter:
        if __package__:
            from . import lighter_response as extra
        else:
            import lighter_response as extra
        nominations = extra.plan()
        parts, mapping = extra.drawings(nominations)
        if extra.report(cfg, nominations, mapping, data["readings"]) != data:
            raise ValueError("Changed measurements")
        if set(folder.iterdir()) != {folder / name for name in parts}:
            raise ValueError("Unexpected drawing inventory")
        jobs = {
            name: (rotor, folder / name, mapping[name]["source"]) for name, rotor in parts.items()
        }
        source = data["solver"]
    else:
        if c.report(cfg, plan, data["library"], data["readings"]) != data:
            raise ValueError("Changed measurements")
        jobs = {k: (c.f.fleet()[k].machine.follower, folder, k) for k in cfg["bodies"]}
        source = data
    groups = {}
    for _, d, key in jobs.values():
        groups.setdefault(d, set()).update(c.state_file(d, key, i) for i in range(9))
    for d, files in groups.items():
        if d.is_symlink() or not d.is_dir() or set(d.glob("*.bin")) != files:
            raise ValueError("Unexpected point inventory")
    return source["library"], jobs


def audit(data, folder, path, lighter=False):
    library, jobs = inventory(data, folder, lighter)
    if c.digest(path) != library:
        raise ValueError("Unexpected library")
    sim = c.Simulator.local()
    frames = []
    for name, rows in data["readings"].items():
        part, directory, key = jobs[name]
        item = dict(id=name, atomic_numbers=part.atoms.numbers, positions_angstrom=part.atoms.xyz)
        first = None
        previous = None
        last = None
        for r in rows:
            file = c.state_file(directory, key, r["index"])
            n = len(part.atoms)
            if file.is_symlink() or file.stat().st_size != 48 * n:
                raise ValueError("Different atom count")
            yf = state.array(n, file.read_bytes(), r["state_sha256"])
            read = state.compare(item, r, yf, first, previous)
            fd = check_endpoint(sim, path, part, r, yf)
            drop = None if not last else budget(last, r)
            frames.append(dict(body=name, index=r["index"], potential_drop_eV=drop, **read, **fd))
            last = r
            previous = yf[:, :3]
            if first is None:
                first = previous
        print("audited", len(frames), "points", flush=True)
    return dict(
        version="lighter-response-audit-v1" if lighter else "compliance-audit-v1",
        script=c.digest(Path(__file__)),
        state_reader=c.digest(Path(state.__file__)),
        observations=c.digest(LIGHTER if lighter else MEASUREMENT),
        library=library,
        atom_records=sum(r["sites"] for r in frames),
        max_fd_error_pN_nm=max(r["absolute_error_pN_nm"] for r in frames),
        max_energy_error_eV=max(r["energy_error_eV"] for r in frames),
        max_force_error_eV_A=max(r["force_error_eV_A"] for r in frames),
        points=frames,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--lighter", action="store_true", help="Verify the twelve follow-up nominations")
    p.add_argument("--library", type=Path, default=c.stationary.SHARED)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--record", type=Path)
    g.add_argument("--verify", type=Path)
    a = p.parse_args()
    if a.record and a.record.exists():
        p.error("Choose a fresh path")
    measurements = LIGHTER if a.lighter else MEASUREMENT
    proof = audit(json.loads(measurements.read_bytes()), a.states, a.library, a.lighter)
    if a.record:
        c.save(a.record, (json.dumps(proof, indent=2, allow_nan=False) + "\n").encode())
    elif c.f.c.encode(proof) != c.f.c.encode(json.loads(a.verify.read_bytes())):
        raise ValueError("Different evidence")
    print("sites", proof["atom_records"])


if __name__ == "__main__":
    main()
