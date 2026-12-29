"""Run a two-cycle compliance exercise with one rotating rim and a fixed hub."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from atompile import compliance as score
from atompile.fetch import digest
from nanollm.gears import stationary
from nanollm.lammps import POTENTIAL_SHA256, Simulator
from nanollm.workshop import compliance as model
from nanollm.workshop import five_loads as f

if __package__:
    from . import body_twist as initial
else:
    import body_twist as initial

CONFIG = Path("configs/compliance.json")
PIN = "f3bada4bb45c212db8c0b080c9957dbd6714a28a08aa1c57e2f5c7f9af3d11b1"
VERSION = 20250722


def inputs():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed exercise")
    cfg = json.loads(CONFIG.read_bytes())
    if (
        cfg["source"] != str(f.DRAWINGS)
        or digest(f.DRAWINGS) != cfg["sha256"]
        or cfg["bodies"] != f.settings()["bodies"][1:]
        or [cfg["hub_A"], cfg["rim_A"]] != [10, 40]
    ):
        raise ValueError("Changed lineup")
    plan = json.loads(f.DRAWINGS.read_bytes())
    if plan != f.plan():
        raise ValueError("Different drawings")
    return cfg, plan


def header(library):
    return dict(
        version="compliance-v1",
        config_sha256=PIN,
        library=library,
        engine=VERSION,
        potential=POTENTIAL_SHA256,
        script=digest(Path(__file__)),
        sources={
            Path(m.__file__).stem
            + (".task" if m is model else ".grade" if m is score else ""): digest(Path(m.__file__))
            for m in [model, score, initial, stationary, model.b, model.parts, f]
        },
        state="Float64 little-endian rows x, y, z in angstrom, then fx, fy, fz in eV/angstrom, in finished follower order. Forces include the internal interactions only.",
    )


def state_file(folder, name, index):
    if name not in f.settings()["bodies"][1:] or type(index) is not int or not 0 <= index < 9:
        raise ValueError("Bad state key")
    return folder / f"{name}.{index}.bin"


def state_bytes(order, positions, forces):
    n = len(order)
    if (
        positions.shape != forces.shape
        or positions.shape != (n, 3)
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order), np.arange(n))
        or not np.isfinite(positions).all()
        or not np.isfinite(forces).all()
    ):
        raise ValueError("Invalid state arrays")
    data = np.empty((n, 6), dtype="<f8")
    data[order, :3] = positions
    data[order, 3:] = forces
    return data.tobytes()


def save(path, raw):
    if path.is_symlink():
        raise ValueError("Unexpected link")
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, path)
    if path.stat().st_size != len(raw) or path.read_bytes() != raw:
        raise ValueError("Different stored file")


def check(fields, order, rotor):
    z, x, edges, hub, rim = fields
    if (
        not np.array_equal(z, rotor.atoms.numbers[order])
        or not np.array_equal(x, rotor.atoms.xyz[order])
        or not np.array_equal(order[edges], rotor.bonds)
        or not np.all(hub[: hub.sum()])
        or (hub & rim).any()
    ):
        raise ValueError("Changed local order")


def measure(sim, library, frame, fields, order, name, cfg, index, previous, base, folder, verify):
    z, x, bonds, hub, rim = fields
    load = cfg["load_pN_nm"][index]
    start = frame.position(previous)[1]
    with initial.check_state(sim, library, z, start, hub) as engine:
        if engine.version != VERSION:
            raise ValueError("Unexpected LAMMPS version")
        point, solver = model.equilibrate(
            frame, engine.compute, previous, load, cfg["force_eV_A"], cfg["torque_error_pN_nm"]
        )
    if not np.array_equal(point.y[hub], x[hub]):
        raise ValueError("Moved fixed shaft")
    with initial.check_state(sim, library, z, point.y, hub) as engine:
        energy, forces = engine.compute(point.y)
    first = point.y if base is None else base
    torque = -initial.torque(point.y[rim], forces[rim])
    raw = state_bytes(order, point.y, forces)
    if folder is not None:
        path = state_file(folder, name, index)
        if verify and not path.is_file():
            raise ValueError("Missing saved state")
        save(path, raw)
    record = dict(
        index=index,
        load_pN_nm=load,
        angle_mdeg=math.degrees(point.angle) * 1000,
        energy_eV=energy,
        holding_pN_nm=torque * model.EV_TO_PN_NM,
        hub_pN_nm=-initial.torque(point.y[hub], forces[hub]) * model.EV_TO_PN_NM,
        max_departure_A=float(np.max(np.linalg.norm(point.y - first, axis=1))),
        max_increment_A=float(np.max(np.linalg.norm(point.y - start, axis=1))),
        mobile_norm_eV_A=float(np.linalg.norm(forces[frame.free])),
        net_torque_eV_rad=abs(initial.torque(point.y, forces)),
        net_force_eV_A=float(np.linalg.norm(forces.sum(axis=0))),
        repeat_force_eV_A=float(np.max(np.abs(point.force - forces))),
        repeat_energy_eV=abs(point.energy - energy),
        contacts=initial.contacts(z, point.y, bonds),
        state_sha256=hashlib.sha256(raw).hexdigest(),
        solver=solver,
    )
    return point.q, first, record


def cycle(sim, path, cfg, name, rotor, folder, verify=False):
    fields = initial.fixture(rotor)
    hub = f.c.radii(rotor.atoms.xyz) <= cfg["hub_A"]
    order = np.r_[np.flatnonzero(hub), np.flatnonzero(~hub)]
    check(fields, order, rotor)
    frame = model.field(fields)
    rows = []
    previous = frame.zeros()
    base = None
    for i in range(len(cfg["load_pN_nm"])):
        previous, base, record = measure(
            sim, path, frame, fields, order, name, cfg, i, previous, base, folder, verify
        )
        rows.append(record)
        print(
            "checked" if verify else "measured",
            name,
            i + 1,
            "of",
            len(cfg["load_pN_nm"]),
            flush=True,
        )
    return rows


def report(cfg, plan, library, records):
    if list(records) != cfg["bodies"]:
        raise ValueError("Changed recordings")
    grades = {k: score.assess(cfg, v) for k, v in records.items()}
    return dict(
        **header(library),
        plan=cfg["sha256"],
        readings=records,
        judgments=grades,
        limits=score.leaders(cfg, plan, grades),
    )


def accessible(folder, verify, reserve):
    if folder is None:
        return
    if folder.is_symlink():
        raise ValueError("Unexpected states link")
    if verify:
        if not folder.is_dir():
            raise ValueError("Missing states")
    else:
        folder.mkdir(exist_ok=True)
        f.budget(folder, reserve, 64_000_000)


def run(args):
    cfg, plan = inputs()
    output = args.record or args.verify or args.check
    if output.is_symlink() or args.record and output.exists():
        raise ValueError("Choose an unused measurement file")
    saved = json.loads(output.read_bytes()) if not args.record else None
    if args.check:
        summary = report(cfg, plan, saved["library"], saved["readings"])
        if f.c.encode(summary) != f.c.encode(saved):
            raise ValueError("Changed result")
        return summary
    path = args.library
    library = digest(path)
    if saved is not None and library != saved["library"]:
        raise ValueError("Different engine")
    if args.record:
        f.budget(output.parent, args.reserve_gb, 5_000_000)
    accessible(args.states, bool(args.verify), args.state_reserve_gb)
    sim = Simulator.local()
    readings = {}
    fixture = None
    for name in cfg["bodies"]:
        rotor = f.fleet()[name].machine.follower
        z, x, _, hub, rim = initial.fixture(rotor)
        support = tuple((z[m].tobytes(), x[m].tobytes()) for m in (hub, rim))
        if fixture is not None and support != fixture:
            raise ValueError("Changed clamps")
        fixture = support
        readings[name] = cycle(sim, path, cfg, name, rotor, args.states, bool(args.verify))
    summary = report(cfg, plan, library, readings)
    if args.verify:
        if f.c.encode(summary) != f.c.encode(saved):
            raise ValueError("Different measurements")
    else:
        save(output, (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--states", type=Path, help="Keep the local positions and fresh forces for each point"
    )
    p.add_argument("--library", type=Path, default=stationary.SHARED)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--state-reserve-gb", type=float, default=10)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--record", type=Path)
    m.add_argument("--verify", type=Path)
    m.add_argument("--check", type=Path, help="Check stored scores only")
    args = p.parse_args()
    if args.states is not None and args.check:
        p.error("Only recording and repeating use --states")
    data = run(args)
    print("checked", sum(len(a) for a in data["readings"].values()), "points")


if __name__ == "__main__":
    main()
