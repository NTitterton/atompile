"""Remove contact and the external torque. Keep the actual loaded distortion."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import numpy as np

from atompile import released_rims as q
from atompile.fetch import digest

from . import close_carbons as controls

c, h, d = q.c, q.h, q.d
DEFAULT = Path("runs/released-rims")
pair, free, solve = controls.pair, controls.free, controls.solve
PINS = "bed227cb582ac3360df62894ff107ffdbfdf0d399a371b3b6bd76c07d9eafc7a"


def release(sim, library, body, x):
    if not np.array_equal(body.x[body.hub], x[body.hub]):
        raise ValueError("Unexpected support shift")
    f = controls.fixture(body)
    start = x[f.order]
    metric = solve.driver_metric(f)
    target = c.protocol()["limits"]["target_eV_A"]
    try:
        with controls.stationary.forces(sim, controls.blocks(f, start), path=library) as lib:
            if lib.version != pair.VERSION:
                raise ValueError("Unexpected engine version")
            y, old_energy, old_f, detail = free.relax(
                lib.compute, f, metric, start, 0, target=target
            )
        with controls.stationary.forces(sim, controls.blocks(f, y), path=library) as fresh:
            e, forces = fresh.compute(y)
    except ValueError as ex:
        if str(ex) not in pair.FAILURES:
            raise
        return dict(stop=str(ex), result=None)
    order = np.argsort(f.order)
    raw = pair.encode(y[order], forces[order])
    data = dict(
        energy_eV=float(e),
        state_sha256=hashlib.sha256(raw).hexdigest(),
        atoms=np.frombuffer(raw, dtype="<f8").reshape(-1, 6).tolist(),
        fresh_eV=abs(float(e - old_energy)),
        fresh_eV_A=float(np.max(np.abs(forces - old_f))),
        solver=detail,
    )
    return dict(stop=None, result=data)


def code():
    return {
        m.__name__: digest(Path(m.__file__))
        for m in (q, c, controls, free, solve, pair, controls.stationary)
    } | {"release": digest(Path(__file__))}


def measure(plan, cfg, library, root, *, reverse):
    if library is None:
        raise ValueError("Supply the same shared library")
    sim = controls.Simulator.local()
    engine = pair.header(library)
    if root.is_symlink():
        raise ValueError("Use an ordinary run directory")
    root.mkdir(exist_ok=True, parents=True)
    folder = root / ("repeat" if reverse else "measure")
    if folder.is_symlink():
        raise ValueError("Linked folder")
    folder.mkdir(exist_ok=True)
    for key in sorted(plan, reverse=reverse):
        path = folder / (key + ".json")
        case = plan[key]
        desc = dict(engine=engine, code=code(), protocol=q.PIN, start=case[0])
        if path.exists():
            item = d.read(path, digest(path))
            if any(item[k] != v for k, v in desc.items()):
                raise ValueError("Inconsistent run receipt")
        else:
            item = dict(**desc, **release(sim, library, case[1], case[2]))
        status = q.trial(case, item, cfg)["status"]
        controls.store(path, d.encode(item))
        print(folder.name, key, status, digest(path), flush=True)


def records(plan, root):
    data = {}
    for key in plan:
        name = key + ".json"
        path = root / "measure" / name
        row = d.read(path, digest(path))
        controls.store(root / "repeat" / name, d.encode(row), check=True)
        data[key] = row
    return data


def checked(plan, cfg, data):
    impl = code()
    for item in data.values():
        engine = item["engine"]
        if (
            engine["binary"] != pair.LIBRARY
            or engine["potential"] != pair.POTENTIAL_SHA256
            or engine["lammps"] != pair.VERSION
            or item["code"] != impl
            or item["protocol"] != q.PIN
        ):
            raise ValueError("Different engine, sources or scope")
    return q.summarize(plan, data, cfg)


def run(args):
    cfg = q.protocol()
    db = h.evidence(args.held, sha256=c.protocol()["held_shapes"])
    prior = h.mesh.evidence(args.loaded, sha256=h.PRIOR)
    plan = q.schedule(db, prior, cfg)
    if d.stamp([plan[k][0] for k in sorted(plan)]) != PINS:
        raise ValueError("Different loaded coordinates or atom ordering")
    if args.stage == "seats":
        print(len(plan), PINS)
        return
    if args.stage in ("measure", "repeat"):
        return measure(plan, cfg, args.library, args.root, reverse=args.stage == "repeat")
    if args.stage == "check":
        doc = d.read(q.REPORT, digest(q.REPORT))
        data = d.read(q.RAW, doc["archive_sha256"], q.SIZE, packed=True)
    else:
        data = records(plan, args.root)
    summary = checked(plan, cfg, data)
    if args.stage == "pack":
        raw = d.encode(data)
        if len(raw) > q.SIZE:
            raise ValueError("Release data too large")
        controls.store(q.RAW, gzip.compress(raw, compresslevel=6, mtime=0))
    pin = digest(q.RAW)
    if d.stamp(d.read(q.RAW, pin, q.SIZE, packed=True)) != summary["payload"]:
        raise ValueError("Different release archive")
    doc = d.encode(dict(**summary, archive_sha256=pin, start_sha256=PINS))
    controls.store(q.REPORT, doc, check=args.stage != "pack")
    print(q.REPORT, digest(q.REPORT), summary["counts"], flush=True)
