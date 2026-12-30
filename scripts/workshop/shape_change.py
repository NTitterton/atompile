"""Sample two paths between each pair of observed relaxed states."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import shape_change as sc
from atompile.fetch import digest
from nanollm.workshop import shape_planes as planes

if __package__:
    from . import reverse_rim as reference
else:
    import reverse_rim as reference

p = reference.p
rig = p.rig
encode = reference.encode
NAMES = ("measure", "repeat")
SPEC = Path("configs/shape-change.json")
PLAN = Path("reports/shape-change-plan.json")
DATA = Path("reports/shape-change.json.gz")
REPORT = Path("reports/shape-change.json")
PIN = "63a0af42ff5e96f8b2b280d03038d6a91a4344f8997f1fef0285bb7dacce86f7"
LIMIT = 9_000_000


def setup(args, task):
    rotor, a, b, energy = reference.initial(args, *task)
    j, torque = map(int, task[1].split("."))
    line = sc.Line(rotor.atoms.numbers, rotor.atoms.xyz, a, b, j)
    return rotor, line, j, torque, energy


def plan(args, tasks):
    records = {}
    for name, task in tasks.items():
        rotor, line, j, load, energy = setup(args, task)
        z, base = rotor.atoms.numbers, rotor.atoms.xyz
        frame = p.model.Fixture.build(rotor, j)
        if not np.array_equal(line.hub[frame.order], frame.hub) or not np.allclose(
            line.original[frame.order], frame.load, rtol=0, atol=1e-15
        ):
            raise ValueError("Mismatched support or load field")
        if not np.array_equal(line.a[line.hub], base[line.hub]):
            raise ValueError("Changed hub")
        records[name] = dict(
            sector=j,
            torque=load,
            sites=len(z),
            hub=int(line.hub.sum()),
            length_A=line.length,
            initial=task[0][-2]["state_sha256"],
            changed=task[2]["state_sha256"],
            energy_A_eV=energy[0],
            energy_B_eV=energy[1],
            max_shift_A=float(np.linalg.norm(line.d, axis=1).max()),
        )
    return dict(
        version="shape-change-plan-1",
        study=PIN,
        base=reference.PIN,
        runner=digest(Path(__file__)),
        library=p.original.LIBRARY,
        sources={
            u.__name__: digest(Path(u.__file__))
            for u in (sc, sc.free_states, reference, planes, p.model, p.scale, p.rig.stationary)
        },
        trials=records,
    )


def solver_frame(sim, library, frame, metric, line, k):
    a, b = line.a[frame.order], line.b[frame.order]
    start = sc.blend(a, b, k / sc.INTERVALS)
    with rig.initial.check_state(sim, library, frame.z, start, frame.hub) as engine:
        if engine.version != rig.VERSION:
            raise ValueError("Changed force engine")
        y, e, f, trace = planes.knot(engine.compute, frame, metric, a, b, k)
    restored = np.argsort(frame.order)
    return y[restored], e, f[restored], trace


def evaluate(sim, library, rotor, y):
    """A fresh force engine for each sample in the original finished order."""
    z = rotor.atoms.numbers
    n = len(z) // 2
    pair = p.Atoms(z[:n], y[:n]), p.Atoms(z[n:], y[n:])
    with rig.stationary.forces(sim, pair, path=library) as engine:
        if engine.version != rig.VERSION:
            raise ValueError("Changed simulator")
        return engine.compute(y)


def sample(sim, library, rotor, line, index, y):
    e, f = evaluate(sim, library, rotor, y)
    info = line.measure(index, y, f)
    raw = rig.state_bytes(np.arange(len(y)), y, f)
    row = dict(
        index=index,
        energy_eV=e,
        **info,
        contacts=rig.initial.contacts(rotor.atoms.numbers, y, rotor.bonds),
        state_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return row, raw, f


def track(args, rotor, line, frame, folder, energy):
    sim = rig.Simulator.local()
    metric = p.scale.metric(frame)
    interior = {}
    knots = {}
    knots_data = {}
    direction = -1 if args.phase == "repeat" else 1
    for j in range(1, sc.INTERVALS)[::direction]:
        pos, e, f, info = solver_frame(sim, args.library, frame, metric, line, j)
        step = j * sc.SUBDIVISIONS
        row, data, force = sample(sim, args.library, rotor, line, step, pos)
        de = abs(e - row["energy_eV"])
        df = float(np.abs(f - force).max())
        if (
            max(de, df) > 2e-6
            or abs(info["refine"]["residual_eV_A"] - row["tangential_eV_A"]) > 2e-6
        ):
            raise ValueError("Knot force or energy mismatch")
        rig.save(folder / f"knot-{j}.bin", data)
        interior[j] = pos
        knots_data[step] = row
        knots[str(j)] = dict(energy_error_eV=de, force_error_eV_A=df, solver=info)
    path = [interior[i] for i in range(1, sc.INTERVALS)]
    rows = {}
    for name in sc.PATHS[::direction]:
        coords = path if name == "bent" else None
        curve = [None] * (sc.COUNT + 1)
        for j in range(sc.COUNT + 1)[::direction]:
            if coords and j in knots_data:
                record = knots_data[j]
            else:
                y = sc.position(line.a, line.b, coords, j)
                record, _, _ = sample(sim, args.library, rotor, line, j, y)
            curve[j] = record
        if any(
            abs(curve[i]["energy_eV"] - ref_value) > 2e-6
            for i, ref_value in zip((0, -1), energy, strict=True)
        ):
            raise ValueError("Changed endpoint energy")
        rows[name] = curve
    return dict(knots=knots, curves=rows)


def check(result, header):
    failed = result.get("failure")
    if failed is not None:
        if failed not in reference.s.lab.FAILURES or len(result) != 1:
            raise ValueError("Unknown stop")
        return dict(resolved=False, changes_eV=None, paths=None, stop=failed)
    paths = result["curves"]
    knots = result["knots"]
    if sorted(knots) != [str(k) for k in range(1, sc.INTERVALS)]:
        raise ValueError("Missing constrained states")
    for k, note in knots.items():
        ref = paths["bent"][int(k) * sc.SUBDIVISIONS]
        if (
            any(not 0 <= note[key] <= 2e-6 for key in ("energy_error_eV", "force_error_eV_A"))
            or not abs(note["solver"]["refine"]["residual_eV_A"] - ref["tangential_eV_A"]) <= 2e-6
        ):
            raise ValueError("Inconsistent knot audit")
    if any(
        abs(paths["straight"][i]["energy_eV"] - header[key]) > 2e-6
        for i, key in ((0, "energy_A_eV"), (-1, "energy_B_eV"))
    ):
        raise ValueError("Changed unloaded states")
    return dict(**sc.compare(paths, header["torque"]), stop=None)


def verify(folder, result, header):
    info = check(result, header)
    if not info["stop"]:
        expected = {"receipt.json"}
        for i in range(1, sc.INTERVALS):
            row = result["curves"]["bent"][sc.SUBDIVISIONS * i]
            name = f"knot-{i}.bin"
            p.positions(folder, name, row, header["sites"])
            expected.add(name)
        reference.inventory(folder, expected)
    return info


def perform(job):
    name, task, header, args = job
    folder = args.root / args.phase / name
    if folder.is_symlink():
        raise ValueError("Unexpected study link")
    folder.mkdir(mode=0o700, exist_ok=True)
    target = folder / "receipt.json"
    if target.exists():
        records = json.loads(reference.g.audit.regular(target))
    else:
        rotor, line, j, _, energy = setup(args, task)
        frame = p.model.Fixture.build(rotor, j)
        try:
            records = track(args, rotor, line, frame, folder, energy)
        except ValueError as exc:
            if str(exc) not in reference.s.lab.FAILURES:
                raise
            records = dict(failure=str(exc))
        check(records, header)
        rig.save(target, encode(records))
    verify(folder, records, header)
    if args.phase == "repeat":
        first = args.root / "measure" / name
        if reference.g.audit.regular(first / target.name) != encode(records):
            raise ValueError("Paths did not reproduce")
        verify(first, records, header)
    return name


def run(args, tasks, header):
    if args.root.is_symlink() or any(
        args.root.resolve() == d.resolve() for d in [args.initial, args.restarted, args.releases]
    ):
        raise ValueError("Choose a new state directory")
    args.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    reference.space(args.root, args.reserve_gb, 188_000_000)
    if not args.library or digest(args.library) != p.original.LIBRARY:
        raise ValueError("Need the same force library")
    folder = args.root / args.phase
    if folder.is_symlink():
        raise ValueError("Unexpected link")
    folder.mkdir(mode=0o700, exist_ok=True)
    names = list(tasks)
    if args.phase == "repeat":
        reference.inventory(args.root / "measure", tasks)
        names.reverse()
    jobs = [(name, tasks[name], header[name], args) for name in names]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as workers:
        for i, name in enumerate(workers.map(perform, jobs), 1):
            print(args.phase, i, len(names), name, flush=True)
    reference.inventory(folder, names)


def collect(args, headers):
    for sub in NAMES:
        reference.inventory(args.root / sub, headers)
    records = {}
    for name, header in headers.items():
        for mode in NAMES:
            folder = args.root / mode / name
            content = reference.g.audit.regular(folder / "receipt.json")
            item = json.loads(content)
            verify(folder, item, header)
            if content != encode(records.setdefault(name, item)):
                raise ValueError("Different forward or reverse path")
    return records


def summarize(headers, records):
    if set(headers) != set(records):
        raise ValueError("Incomplete histories")
    return {name: check(records[name], header) for name, header in headers.items()}


def pack(args, headers):
    record = args.phase == "pack"
    rows = None if args.phase == "check" else collect(args, headers)
    if DATA.is_symlink() or REPORT.is_symlink():
        raise ValueError("Unexpected result link")
    if record:
        body = encode(rows)
        if len(body) > LIMIT or DATA.exists() or REPORT.exists():
            raise ValueError("Choose new outputs and check file size")
        reference.space(DATA.parent, args.output_reserve_gb, 2 * LIMIT)
        rig.save(DATA, gzip.compress(body, mtime=0))
    with gzip.open(DATA, "rb") as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT or (rows is not None and raw != encode(rows)):
        raise ValueError("Different sample records")
    contents = json.loads(raw)
    if raw != encode(contents):
        raise ValueError("Unknown record representation")
    results = summarize(headers, contents)
    summary = dict(
        version="shape-change-1",
        plan=args.plan,
        samples=digest(DATA),
        counts=sc.totals(results),
        histories=results,
    )
    reference.g.audit.output(REPORT, record, summary)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("plan", "confirm", *NAMES, "pack", "verify", "check"))
    cli.add_argument("--plan")
    cli.add_argument("--initial", type=Path, default=Path("runs/sector-flex"))
    cli.add_argument("--restarted", type=Path, default=Path("runs/sector-restarts"))
    cli.add_argument("--releases", type=Path, default=Path("runs/rim-release"))
    cli.add_argument("--root", type=Path, default=Path("runs/shape-change"))
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    cli.add_argument("--library", type=Path)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    args = cli.parse_args()
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Changed path experiment")
    cfg = json.loads(SPEC.read_bytes())
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["source"].items()) or (
        cfg["intervals"],
        cfg["samples_per_interval"],
        cfg["force_tolerance_eV_A"],
        cfg["energy_tolerance_eV"],
        cfg["plane_error"],
    ) != (sc.INTERVALS, sc.SUBDIVISIONS, sc.FORCE, sc.TOLERANCE, sc.AXIS):
        raise ValueError("Changed inputs or settings")
    if args.phase in ("plan", "confirm"):
        if args.plan:
            cli.error("Unexpected plan hash")
        tasks, _ = reference.resolve()
        reference.space(PLAN.parent, args.output_reserve_gb, 500000)
        reference.g.audit.output(PLAN, args.phase == "plan", plan(args, tasks))
        return
    if PLAN.is_symlink() or digest(PLAN) != args.plan:
        raise ValueError("Specify a trusted plan")
    doc = json.loads(PLAN.read_bytes())
    if (
        doc["study"] != PIN
        or doc["runner"] != digest(Path(__file__))
        or doc["sources"][sc.__name__] != digest(Path(sc.__file__))
    ):
        raise ValueError("Changed path checker")
    if args.phase in NAMES:
        tasks, _ = reference.resolve()
        if plan(args, tasks) != doc:
            raise ValueError("Changed references")
        run(args, tasks, doc["trials"])
    else:
        pack(args, doc["trials"])


if __name__ == "__main__":
    main()
