"""Measure seven isolated controls and preserve their coordinates and forces."""

from __future__ import annotations

import gzip
import hashlib
import shutil
from pathlib import Path

import numpy as np

from atompile import close_carbons as q
from atompile.fetch import digest
from nanollm.gears import stationary
from nanollm.geometry import Atoms
from nanollm.lammps import Simulator

from . import loaded_mesh as solve
from . import loaded_pair as pair
from . import sector_forces as free

h, d = q.h, q.d
DEFAULT = Path("runs/close-carbons")


def fixture(body):
    """The engine reads two blocks. Both are part of the same wheel and interact normally."""
    order = np.r_[np.flatnonzero(body.hub), np.flatnonzero(~body.hub)]
    bonds = np.argsort(order)[body.bonds]
    return free.Fixture(
        body.z[order], body.x[order], bonds, body.hub[order], np.zeros_like(body.x), order
    )


def blocks(f, x):
    return Atoms(f.z[f.hub], x[f.hub]), Atoms(f.z[~f.hub], x[~f.hub])


def relax(sim, library, body, target):
    f = fixture(body)
    with stationary.forces(sim, blocks(f, f.x), path=library) as lib:
        if lib.version != pair.VERSION:
            raise ValueError("Unexpected LAMMPS version")
        y, old_energy, old_forces, detail = free.relax(
            lib.compute, f, solve.driver_metric(f), f.x, 0, target=target
        )
    with stationary.forces(sim, blocks(f, y), path=library) as fresh:
        energy, forces = fresh.compute(y)
    undo = np.argsort(f.order)
    raw = pair.encode(y[undo], forces[undo])
    return dict(
        state_sha256=hashlib.sha256(raw).hexdigest(),
        energy_eV=float(energy),
        fresh_eV=abs(float(energy - old_energy)),
        fresh_eV_A=float(np.max(np.abs(forces - old_forces))),
        solver=detail,
        atoms=np.frombuffer(raw, dtype="<f8").reshape(-1, 6).tolist(),
    )


def store(path, data, *, check=False):
    if path.is_symlink() or len(data) > q.LIMIT:
        raise ValueError("Unsafe or oversized artifact")
    if path.exists() or check:
        if not path.is_file() or path.stat().st_size != len(data) or path.read_bytes() != data:
            raise ValueError("Missing or different " + path.name)
        return
    if shutil.disk_usage(path.parent).free < 64_000_000:
        raise ValueError("Insufficient space for the small archive")
    with path.open("xb") as f:
        f.write(data)


def measure(shapes, root, library, *, reverse):
    if library is None:
        raise ValueError("Supply the calibrated LAMMPS library")
    meta = pair.header(library)
    sim = Simulator.local()
    cfg = q.protocol()
    root.mkdir(parents=True, exist_ok=True)
    where = root / ("repeat" if reverse else "measure")
    where.mkdir(exist_ok=True)
    if root.is_symlink() or where.is_symlink():
        raise ValueError("Expected ordinary run directories")
    for name in sorted(shapes, reverse=reverse):
        path = where / (name + ".json")
        body = shapes[name]
        receipt = dict(
            rotor=name,
            protocol=q.PIN,
            engine=meta,
            source=digest(Path(__file__)),
            optimizer=digest(Path(free.__file__)),
            reader=digest(Path(q.__file__)),
        )
        # Existing rows are read back with the same source and engine pins.
        if path.exists():
            row = d.read(path, digest(path))
            if row["inputs"] != receipt:
                raise ValueError("Different isolated run")
        else:
            row = dict(
                inputs=receipt, control=relax(sim, library, body, cfg["limits"]["target_eV_A"])
            )
        _, audit = q.control(body, row["control"], cfg["limits"])
        store(path, d.encode(row))
        print(where.name, name, audit["reasons"], audit["state_sha256"], flush=True)


def controls(shapes, root):
    out = {}
    for name in sorted(shapes):
        path = root / "measure" / (name + ".json")
        row = d.read(path, digest(path))
        p = row["inputs"]
        if (
            p["rotor"] != name
            or p["protocol"] != q.PIN
            or p["source"] != digest(Path(__file__))
            or p["optimizer"] != digest(Path(free.__file__))
            or p["reader"] != digest(Path(q.__file__))
            or p["engine"]["binary"] != pair.LIBRARY
            or p["engine"]["potential"] != pair.POTENTIAL_SHA256
            or p["engine"]["lammps"] != pair.VERSION
        ):
            raise ValueError("Different solver or drawing")
        store(root / "repeat" / path.name, d.encode(row), check=True)
        out[name] = row
    return out


def record(db, prior, shapes, data, *, check=False):
    rows = q.measurements(db, prior, shapes)
    summary = q.summarize(shapes, rows, {name: item["control"] for name, item in data.items()})
    raw = d.encode(dict(controls=data, poses=rows))
    if len(raw) > q.LIMIT:
        raise ValueError("Too many records")
    if not check:
        store(q.RAW, gzip.compress(raw, compresslevel=6, mtime=0))
    pin = digest(q.RAW)
    if d.encode(d.read(q.RAW, pin, q.LIMIT, packed=True)) != raw:
        raise ValueError("Different atom arrays or measurements")
    report = d.encode(
        dict(**summary, payload_sha256=hashlib.sha256(raw).hexdigest(), archive_sha256=pin)
    )
    store(q.REPORT, report, check=check)
    print(q.REPORT, digest(q.REPORT), pin, summary["status"])


def run(args):
    cfg = q.protocol()
    db = h.evidence(args.held, sha256=cfg["held_shapes"])
    shapes = q.inputs(db)
    if args.stage in ("measure", "repeat"):
        measure(shapes, args.root, args.library, reverse=args.stage == "repeat")
        return
    prior = h.mesh.evidence(args.loaded, sha256=h.PRIOR)
    if args.stage == "check":
        report = d.read(q.REPORT, digest(q.REPORT))
        saved = d.read(q.RAW, report["archive_sha256"], q.LIMIT, packed=True)
        data = saved["controls"]
        for name, item in data.items():
            if item["inputs"]["rotor"] != name or item["inputs"]["protocol"] != q.PIN:
                raise ValueError("Different recorded control")
    else:
        data = controls(shapes, args.root)
    record(db, prior, shapes, data, check=args.stage != "pack")
