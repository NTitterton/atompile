"""Reassemble an isolated S8 and a prepared follower and solve one static load."""

from __future__ import annotations

import gzip
import hashlib
import math
import shutil
from pathlib import Path

import numpy as np

from atompile import reloaded_rims as q
from atompile.fetch import digest
from nanollm.gears import stationary
from nanollm.lammps import Simulator

from . import close_carbons as controls
from . import loaded_mesh as solve
from . import loaded_pair as pair

d, ms = q.d, q.ms
DEFAULT = Path("runs/reloaded-rims")


def fixture(view):
    return solve.Fixture(view.driver, view.follower, view.axis)


def measure(sim, library, case):
    """Use identical drawing metrics. Only the starting coordinates change."""
    request = q.request(case.details)
    load = request["load_pN_nm"]
    origin = fixture(case.drawing)
    frame = fixture(case.assembly)
    x = frame.positions(frame.zeros())
    if q.signature(x) != case.details["coordinates_sha256"] or not np.array_equal(
        frame.hub, origin.hub
    ):
        raise ValueError("Changed prepared fixture")
    metric = solve.Change(origin)
    try:
        with stationary.forces(sim, pair.pieces(frame, x), path=library) as lib:
            if lib.version != pair.VERSION:
                raise ValueError("Different force engine")
            e0, f0 = lib.compute(x)
            start = ms.evaluate(origin, x, f0)
            step, report = solve.minimize(lib.compute, frame, metric, load)
            y = frame.positions(step)
            old_e, old_f = lib.compute(y)
        with stationary.forces(sim, pair.pieces(frame, y), path=library) as fresh:
            e, f = fresh.compute(y)
        end = ms.evaluate(origin, y, f)
    except ValueError as exc:
        if str(exc) not in pair.FAILURES:
            raise
        return dict(**request, state=None, stop=str(exc)), None
    if (
        abs(e0 - report["initial_eV"]) > 2e-6
        or abs(report["turn_rad"] - end["follower"]["angle_rad"]) > 1e-11
        or abs(report["drop_eV"] - (e0 - e + report["turn_rad"] * load / ms.EV_TO_PN_NM)) > 2e-6
    ):
        raise ValueError("Inconsistent energy or external work")
    raw = pair.encode(y, f)
    rec = dict(
        **request,
        state=hashlib.sha256(raw).hexdigest(),
        stop=None,
        solver=report,
        start=start,
        final=end,
        energy_eV=e,
        lag=request["rigid"]["lag"] + end["follower"]["angle_rad"] / (math.pi / 8),
        fresh_energy_eV=abs(e - old_e),
        fresh_force_eV_A=float(np.max(np.abs(f - old_f))),
    )
    return rec, raw


def probe(sim, library, case, row, raw):
    if row["stop"] is not None:
        if raw is not None or row["state"] is not None:
            raise ValueError("State after solver stop")
        return dict(stop=row["stop"])
    state = q.read_state(case.drawing, row, raw)
    x = state[:, :3].copy()
    frame = fixture(case.drawing)
    with stationary.forces(sim, pair.pieces(frame, x), path=library) as engine:
        if engine.version != pair.VERSION:
            raise ValueError("Different auditing engine")
        e, f = engine.compute(x)
        derivatives = pair.energy_derivatives(engine.compute, frame, x)
    err = max(
        abs(v["extrapolated_pN_nm"] - row["final"][k]["total_pN_nm"])
        for k, v in zip(("driver", "follower"), derivatives, strict=True)
    )
    return dict(
        stop=None,
        sites=len(state),
        derivatives=derivatives,
        error_pN_nm=err,
        energy_error_eV=abs(e - row["energy_eV"]),
        force_error_eV_A=float(np.max(np.abs(f - state[:, 3:]))),
    )


def code():
    modules = (
        q,
        q.shapes,
        q.h,
        q.h.mesh,
        q.h.gear_states,
        ms,
        q.judge,
        stationary,
        controls,
        pair,
        solve,
        solve.sector_metric,
    )
    return {m.__name__: digest(Path(m.__file__)) for m in modules} | {
        "reload": digest(Path(__file__))
    }


def blocks(folder, key, case, item):
    path = folder / (key + ".bin")
    row = item["record"]
    if row["stop"] is not None:
        if path.exists() or path.is_symlink() or row["state"] is not None:
            raise ValueError("Unexpected atom data")
        return None
    if path.is_symlink() or not path.is_file() or path.stat().st_size != 48 * q.SITES:
        raise ValueError("Missing atomic state")
    raw = path.read_bytes()
    q.read_state(case.drawing, row, raw)
    return raw


def execute(plan, rules, args):
    if args.library is None:
        raise ValueError("Supply the calibrated shared library")
    sim = Simulator.local()
    engine = pair.header(args.library)
    if args.root.is_symlink() or (args.root / args.stage).is_symlink():
        raise ValueError("Use an ordinary directory")
    folder = args.root / args.stage
    folder.mkdir(parents=True, exist_ok=True)
    impl = code()
    for key in sorted(plan, reverse=args.stage == "repeat"):
        if shutil.disk_usage(folder).free < args.reserve_bytes + 2_000_000:
            raise ValueError("Insufficient space")
        path = folder / (key + ".json")
        case = plan[key]
        meta = dict(start=case.details, code=impl, engine=engine, protocol=q.PIN)
        if path.exists():
            item = d.read(path, digest(path))
            if any(item[k] != v for k, v in meta.items()):
                raise ValueError("Changed run receipt")
        else:
            row, raw = measure(sim, args.library, case)
            audit = probe(sim, args.library, case, row, raw)
            item = dict(**meta, record=row, check=audit)
            if raw is not None:
                controls.store(folder / (key + ".bin"), raw)
        blocks(folder, key, case, item)
        marked = q.grade(case.details, item, rules)
        controls.store(path, d.encode(item))
        print(
            args.stage,
            key,
            marked["status"],
            marked["input_pN_nm"],
            marked["flags"],
            digest(path),
            flush=True,
        )


def collect(plan, root):
    result = {}
    for phase in ("measure", "repeat"):
        folder = root / phase
        if root.is_symlink() or folder.is_symlink() or not folder.is_dir():
            raise ValueError("Missing regular run folder")
        expected = set()
        for key, case in sorted(plan.items()):
            path = folder / (key + ".json")
            item = d.read(path, digest(path))
            expected.add(path.name)
            if blocks(folder, key, case, item) is not None:
                expected.add(key + ".bin")
            if phase == "measure":
                result[key] = item
            elif d.encode(result[key]) != d.encode(item):
                raise ValueError("Changed reload on repeat")
        if {p.name for p in folder.iterdir()} != expected:
            raise ValueError("Wrong run directory inventory")
    return result


def checked(start, cfg, rules, entries):
    impl = code()
    if not entries:
        raise ValueError("No recorded loads")
    engine = next(iter(entries.values()))["engine"]
    for item in entries.values():
        if (
            item["engine"] != engine
            or engine["binary"] != pair.LIBRARY
            or engine["potential"] != pair.POTENTIAL_SHA256
            or engine["lammps"] != pair.VERSION
            or engine["implementation"] != impl[pair.__name__]
            or item["code"] != impl
            or item["protocol"] != q.PIN
        ):
            raise ValueError("Different software or load")
    return q.summarize(start, entries, cfg, rules)


def run(args):
    cfg, rules = q.protocol()
    if args.stage == "check":
        doc = d.read(q.REPORT, digest(q.REPORT))
        start = d.read(q.STARTS, doc["start_sha256"])
        entries = d.read(q.RAW, doc["archive_sha256"], q.SIZE, packed=True)
    else:
        held = q.h.evidence(args.held, sha256=cfg["held_shapes"])
        release = q.shapes.evidence(args.released, sha256=cfg["released_shapes"])
        plan = q.schedule(held, release, cfg, rules)
        start = q.starts(plan)
        controls.store(q.STARTS, d.encode(start), check=args.stage != "plan")
        if args.stage == "plan":
            print(q.STARTS, digest(q.STARTS), len(plan), flush=True)
            return
        if d.read(q.STARTS, args.plan) != start:
            raise ValueError("Changed starts")
        if args.stage == "confirm":
            print(digest(q.STARTS), flush=True)
            return
        if args.stage in ("measure", "repeat"):
            return execute(plan, rules, args)
        entries = collect(plan, args.root)
    result = checked(start, cfg, rules, entries)
    if args.stage == "pack":
        raw = d.encode(entries)
        if len(raw) > q.SIZE:
            raise ValueError("Oversized measurements")
        controls.store(q.RAW, gzip.compress(raw, compresslevel=6, mtime=0))
    pin = digest(q.RAW)
    if d.stamp(d.read(q.RAW, pin, q.SIZE, packed=True)) != result["payload"]:
        raise ValueError("Different measurement payload")
    receipt = d.encode(dict(**result, archive_sha256=pin))
    controls.store(q.REPORT, receipt, check=args.stage != "pack")
    print(q.REPORT, digest(q.REPORT), result["all"], flush=True)
