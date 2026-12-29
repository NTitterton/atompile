"""Measure and independently check seven gears under five fixed interactions."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from nanollm.workshop import force_choices as fields

if __package__:
    from . import check_compliance as check
    from . import small_rim_cycles as reference
else:
    import check_compliance as check
    import small_rim_cycles as reference

rig = check.c
d = fields.d
c = d.c
digest = d.digest
state = check.state
ROOT = Path("runs/force-choices")
CASES = [(field, gear) for field in fields.SCHEDULE for gear in fields.ORDER]
LIMIT = 12_000_000


def original():
    """Every control predates the comparison. Keep even a known failure."""
    a = d.read(d.EARLIER)
    b = d.read(d.RELAXED)
    q = d.read(Path("reports/five-chains.json"))
    extra = d.read(Path("reports/reinforce-loads.json"))
    small = reference.read(d.TRACES)
    if d.read(d.CYCLES)["payload"] != hashlib.sha256(c.encode(small)).hexdigest():
        raise ValueError("Different previous load archive")
    drivers, body = c.stock()
    gears, _ = d.fleet()
    known = {}
    for label, mask in zip(fields.ORDER[:4], d.settings()["bodies"], strict=True):
        src = a if label in ("reference", "ring") else b
        prior = dict(failure=None, readings=src["readings"][mask])
        known[label] = (gears["963." + mask]["fixed"].machine.follower, prior)
    for label, mask in [("traded", "-----"), ("reinforced", "ABCDE")]:
        uid = q["masks"][mask]
        candidate = q["finalists"][uid]["body"]
        ids = np.asarray(candidate["body_carbons"])
        part = body.build(ids).part
        if (
            c.stamp(ids) != uid
            or c.mass(drivers.atoms) + c.mass(part.atoms) != candidate["pair_mDa"]
        ):
            raise ValueError("Changed reinforcement")
        known[label] = (part, extra["trials"][uid])
    key = "975.240317-refresh-296"
    known["small"] = (gears[key]["fixed"].machine.follower, small[key])
    return drivers, known


def prepare(pin=None):
    spec = fields.settings()
    cfg, _ = rig.inputs()
    driver, known = original()
    drawings = {}
    for name, (part, trial) in known.items():
        if len(trial["readings"]) != 9 or trial["failure"] is not None:
            raise ValueError("Expected nine known states")
        drawings[name] = dict(
            follower=d.f.signature(part),
            sites=len(part.atoms),
            mass_mDa=c.mass(driver.atoms) + c.mass(part.atoms),
            diameter_A=part.radius * 2,
            control=hashlib.sha256(c.encode(trial)).hexdigest(),
            previous=fields.grading.describe(cfg, trial),
        )
    if (
        tuple(drawings) != fields.ORDER
        or len({v["follower"] for v in drawings.values()}) != len(drawings)
        or drawings["reference"]["mass_mDa"] != spec["reference_mDa"]
        or drawings["traded"]["mass_mDa"] != drawings["thinner"]["mass_mDa"]
    ):
        raise ValueError("Unexpected lineup")
    plan = dict(
        version="force-choices-plan-1",
        protocol=fields.PIN,
        driver=d.f.signature(driver),
        library=reference.LIBRARY,
        parameters=spec["parameters"],
        force_fields=spec["force_fields"],
        commands=digest(Path(__file__)),
        interactions=digest(Path(fields.__file__)),
        decisions=digest(Path(fields.grading.__file__)),
        drawings=drawings,
        order=[list(k) for k in CASES],
    )
    if pin is not None and (
        fields.PLAN.is_symlink() or digest(fields.PLAN) != pin or d.read(fields.PLAN) != plan
    ):
        raise ValueError("Changed force choices")
    return cfg, plan, known


def compute(args, field, z, y, n):
    return fields.engine(args.library, args.parameters, field, z, y, n)


def equilibrate(args, field, frame, values, previous, cfg, index, order, first):
    z, x, bonds, hub, rim = values
    n = int(hub.sum())
    if not hub[:n].all():
        raise ValueError("Unexpected fixed order")
    load = cfg["load_pN_nm"][index]
    start = frame.position(previous)[1]
    with compute(args, field, z, start, n) as backend:
        point, solver = rig.model.equilibrate(
            frame, backend.compute, previous, load, cfg["force_eV_A"], cfg["torque_error_pN_nm"]
        )
    if not np.array_equal(x[hub], point.y[hub]):
        raise ValueError("Moved hub")
    with compute(args, field, z, point.y, n) as backend:
        energy, force = backend.compute(point.y)
    first = point.y if first is None else first
    raw = rig.state_bytes(order, point.y, force)
    torque = rig.initial.torque
    factor = rig.model.EV_TO_PN_NM
    row = dict(
        index=index,
        load_pN_nm=load,
        angle_mdeg=math.degrees(point.angle) * 1000,
        energy_eV=energy,
        holding_pN_nm=-torque(point.y[rim], force[rim]) * factor,
        hub_pN_nm=-torque(point.y[hub], force[hub]) * factor,
        max_departure_A=float(np.linalg.norm(point.y - first, axis=1).max()),
        max_increment_A=float(np.linalg.norm(point.y - start, axis=1).max()),
        mobile_norm_eV_A=float(np.linalg.norm(force[frame.free])),
        net_torque_eV_rad=abs(torque(point.y, force)),
        net_force_eV_A=float(np.linalg.norm(force.sum(axis=0))),
        repeat_force_eV_A=float(np.max(np.abs(point.force - force))),
        repeat_energy_eV=abs(point.energy - energy),
        contacts=rig.initial.contacts(z, point.y, bonds),
        state_sha256=hashlib.sha256(raw).hexdigest(),
        solver=solver,
    )
    return point.q, first, row, raw


def read(folder, name):
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Unexpected state record")
    return d.read(path)


def solve(args, cfg, field, gear, part, folder):
    verify = args.phase == "repeat"
    rig.accessible(folder, verify, args.reserve_gb)
    values = rig.initial.fixture(part)
    hub = c.radii(part.atoms.xyz) <= cfg["hub_A"]
    order = np.r_[np.flatnonzero(hub), np.flatnonzero(~hub)]
    rig.check(values, order, part)
    frame = rig.model.field(values)
    previous = frame.zeros()
    first = None
    points = []
    failure = None
    for i in range(len(cfg["load_pN_nm"])):
        try:
            previous, first, row, raw = equilibrate(
                args, field, frame, values, previous, cfg, i, order, first
            )
        except ValueError as ex:
            if str(ex) not in reference.solver.FAILURES:
                raise
            failure = str(ex)
            break
        path = folder / f"{i}.bin"
        if verify and not path.is_file():
            raise ValueError("Missing archived state")
        rig.save(path, raw)
        points.append(row)
        print(args.phase, field, gear, len(points), flush=True)
    trial = dict(readings=points, failure=failure)
    path = folder / "cycle.json"
    receipt = dict(plan=args.plan, model=field, gear=gear, trial=trial)
    if verify and not path.is_file():
        raise ValueError("Missing earlier trial")
    rig.save(path, c.encode(receipt))
    return trial


def validate(folder, plan, trial, field, name, part, prior):
    if field == "original" and c.encode(trial) != c.encode(prior):
        raise ValueError("Previously measured AIREBO control changed")
    h = trial["failure"]
    if h is not None and h not in reference.solver.FAILURES:
        raise ValueError("Unexpected interruption")
    paths = {f"{i}.bin" for i in range(len(trial["readings"]))} | {"cycle.json"}
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != paths:
        raise ValueError("Changed state listing")
    for i, row in enumerate(trial["readings"]):
        path = folder / f"{i}.bin"
        if (
            path.is_symlink()
            or path.stat().st_size != 48 * len(part.atoms)
            or digest(path) != row["state_sha256"]
        ):
            raise ValueError("Changed state arrays")
    if c.encode(read(folder, "cycle.json")) != c.encode(
        dict(plan=plan, model=field, gear=name, trial=trial)
    ):
        raise ValueError("Changed force conditions or results")


def run_one(job):
    args, cfg, key, part, prior = job
    field, name = key
    folder = args.root / (field + "." + name)
    trial = solve(args, cfg, field, name, part, folder)
    validate(folder, args.plan, trial, field, name, part, prior)
    fields.grading.describe(cfg, trial)
    if args.phase == "repeat":
        rig.save(
            args.root / (folder.name + ".verified"),
            c.encode(dict(plan=args.plan, sha256=digest(folder / "cycle.json"))),
        )
    return key


def inventory(args, known):
    trials = {k: {} for k in fields.SCHEDULE}
    expected = set()
    for field, name in CASES:
        part, prior = known[name]
        folder = args.root / (field + "." + name)
        trial = read(folder, "cycle.json")["trial"]
        validate(folder, args.plan, trial, field, name, part, prior)
        marker = folder.name + ".verified"
        if read(args.root, marker) != dict(plan=args.plan, sha256=digest(folder / "cycle.json")):
            raise ValueError("Missing repeat")
        expected.update([folder.name, marker])
        trials[field][name] = trial
    if {p.name for p in args.root.iterdir()} != expected:
        raise ValueError("Unexpected files among force trials")
    return trials


def proof(args, part, field, folder, trial):
    z, x = part.atoms.numbers, part.atoms.xyz
    item = dict(atomic_numbers=z, positions_angstrom=x)
    graph = fields.distance_map(part.bonds)
    rim = c.radii(x) >= 40
    first = previous = last = None
    result = []
    for i, row in enumerate(trial["readings"]):
        yf = state.array(len(x), (folder / f"{i}.bin").read_bytes(), row["state_sha256"])
        recovered = state.compare(item, row, yf, first, previous)
        y = yf[:, :3]
        with compute(args, field, z, y, len(z) // 2) as backend:
            energy, forces = backend.compute(y)
            wide, narrow, fd = check.finite_difference(backend.compute, y, rim)
        if rig.initial.contacts(z, y, part.bonds) != row["contacts"]:
            raise ValueError("Changed distance check")
        close = fields.carbon_pairs(part, y, graph)
        if len(close) != row["contacts"]["extra_cc"]:
            raise ValueError("Wrong extra contact inventory")
        result.append(
            dict(
                index=i,
                **recovered,
                energy_error_eV=abs(energy - row["energy_eV"]),
                force_error_eV_A=float(np.max(np.abs(forces - yf[:, 3:]))),
                difference_pN_nm=[wide, narrow],
                error_pN_nm=abs(row["holding_pN_nm"] - fd),
                drop_eV=check.budget(last, row) if last is not None else None,
                close=close,
            )
        )
        if first is None:
            first = y
        previous = y
        last = row
    return result


def audit(args, known, trials):
    data = {}
    for field, name in CASES:
        key = field + "." + name
        data[key] = proof(args, known[name][0], field, args.root / key, trials[field][name])
        print("audited", len(data), "of", len(CASES), flush=True)
    return dict(plan=args.plan, summary=fields.summarize(data), records=data)


def grade(args, cfg, plan, known, trials, history):
    if history["plan"] != args.plan or fields.summarize(history["records"]) != history["summary"]:
        raise ValueError("Different audit summary")
    if set(history["records"]) != {k + "." + n for k, n in CASES}:
        raise ValueError("Incomplete state audit")
    for field, name in CASES:
        trial = trials[field][name]
        if field == "original" and c.encode(trial) != c.encode(known[name][1]):
            raise ValueError("Control changed")
        if trial["failure"] is not None and trial["failure"] not in reference.solver.FAILURES:
            raise ValueError("Unexpected solver failure")
        records = history["records"][field + "." + name]
        part = known[name][0]
        graph = fields.distance_map(part.bonds)
        prior = None
        for row, m in zip(trial["readings"], records, strict=True):
            if (
                m["sites"] != len(part.atoms)
                or row["load_pN_nm"] != m["applied_pN_nm"]
                or row["contacts"]["extra_cc"] != len(m["close"])
            ):
                raise ValueError("Different geometry or load")
            for k in ("angle_mdeg", "hub_pN_nm", "holding_pN_nm"):
                state.close(m[k], row[k], 1e-7)
            if prior is not None:
                state.close(check.budget(prior, row), m["drop_eV"])
            elif m["drop_eV"] is not None:
                raise ValueError("Unexpected starting drop")
            for contact in m["close"]:
                i, j = contact["pair"]
                if not (
                    part.atoms.numbers[i] == part.atoms.numbers[j] == 6
                    and contact["hops"] == fields.steps(graph, i, j)
                ):
                    raise ValueError("Wrong carbon path")
                state.close(
                    contact["initial_A"], np.linalg.norm(part.atoms.xyz[i] - part.atoms.xyz[j])
                )
            prior = row
    data = fields.grading.score(cfg, plan, trials)
    if data["states"] != history["summary"]["points"]:
        raise ValueError("Incomplete point count")
    return dict(
        version="force-choices-1",
        plan=args.plan,
        trials=digest(fields.RAW),
        audit=digest(fields.AUDIT),
        **data,
    )


def save(path, data, record):
    if path.is_symlink() or path.exists() == record:
        raise ValueError("Record new files or verify the originals")
    rig.save(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(path, digest(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("plan", "measure", "repeat", "pack", "check"))
    p.add_argument("--plan")
    p.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    p.add_argument(
        "--parameters", type=Path, default=Path("lammps-stable_22Jul2025_update3/potentials")
    )
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=len(CASES))
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    active = args.phase in ("measure", "repeat")
    if (args.phase != "plan") != bool(args.plan) or (args.phase in ("plan", "pack")) != (
        args.record or args.verify
    ):
        p.error(
            "Supply the plan digest after planning. Use --record or --verify for plan and pack only."
        )
    if not 0 <= args.start < args.end <= len(CASES) or (
        not active and (args.start, args.end) != (0, len(CASES))
    ):
        p.error("A subrange is only valid for measure and repeat")
    cfg, plan, known = prepare(args.plan)
    if args.phase == "plan":
        rig.f.budget(fields.PLAN.parent, args.output_reserve_gb, LIMIT)
        save(fields.PLAN, plan, args.record)
        return
    if args.phase != "check":
        if digest(args.library) != reference.LIBRARY:
            raise ValueError("Use the original library")
        for k in fields.SCHEDULE:
            fields.parameters(args.parameters, k)
        if args.root.is_symlink() or (args.phase != "measure" and not args.root.is_dir()):
            raise ValueError("Missing or invalid state root")
    if active:
        args.root.mkdir(parents=True, exist_ok=True)
        keys = CASES[args.start : args.end]
        rig.f.budget(args.root, args.reserve_gb, len(keys) * 6_000_000)
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=get_context("spawn")
        ) as workers:
            jobs = [(args, cfg, key, *known[key[1]]) for key in keys]
            for i, done in enumerate(workers.map(run_one, jobs), 1):
                print(args.phase, i, len(keys), *done, flush=True)
        return
    if args.phase == "pack":
        rig.f.budget(fields.RAW.parent, args.output_reserve_gb, 3 * LIMIT)
        trials = inventory(args, known)
        history = audit(args, known, trials)
        raw = c.encode(trials)
        if len(raw) > LIMIT or fields.RAW.is_symlink() or fields.RAW.exists() == args.record:
            raise ValueError("Different destination or excessive archive")
        if args.record:
            rig.save(fields.RAW, gzip.compress(raw, mtime=0))
        if c.encode(reference.read(fields.RAW)) != raw:
            raise ValueError("Changed measurements")
        save(fields.AUDIT, history, args.record)
    else:
        trials = reference.read(fields.RAW)
        history = read(fields.AUDIT.parent, fields.AUDIT.name)
    result = grade(args, cfg, plan, known, trials, history)
    save(fields.RESULT, result, args.record)


if __name__ == "__main__":
    main()
