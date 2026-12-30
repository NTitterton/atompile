"""Apply alternating pulses from observed lower-energy states. No new geometry search."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import shutil
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

from atompile import rim_reversal as rr
from atompile.fetch import digest

if __package__:
    from . import grade_rim_release as g
else:
    import grade_rim_release as g

s, p, encode = g.sim, g.sim.p, g.sim.encode
SPEC = Path("configs/rim-reversal.json")
PIN = "d947ae61fa35656dd686e60686a08f6491e52556c3ac08f21e37cec8f98dae9d"
RAW = Path("reports/rim-reversal.json.gz")
RESULT = Path("reports/rim-reversal.json")
CAP = 12_000_000


def resolve():
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Different pulse experiment")
    config = json.loads(g.audit.regular(SPEC))
    for path, pin in config["source"].items():
        if Path(path).is_symlink() or digest(Path(path)) != pin:
            raise ValueError("Different release study")
    if (rr.DISTANCE, rr.ENERGY, list(rr.r.flex.LEVELS)) != (
        config["distance_A"],
        config["energy_eV"],
        config["torque_pN_nm"],
    ):
        raise ValueError("Changed tolerances or loads")
    previous = g.verified(digest(s.PLAN), digest(s.CHECKED))
    if previous != json.loads(g.audit.regular(s.RESULT)):
        raise ValueError("Changed decision")
    plan, jobs, limits = s.assignments()
    if plan != json.loads(g.audit.regular(s.PLAN)):
        raise ValueError("Existing measurements have changed")
    by_name = {s.key(job): job for job in jobs}
    audit = json.loads(g.audit.regular(s.CHECKED))["states"]
    tasks = {}
    for (key, step), comparison in rr.select(previous).items():
        entry = audit[key][step]
        if rr.r.decision(entry, limits) != comparison:
            raise ValueError("Inconsistent endpoints")
        tasks[key + "." + step] = (by_name[key], step, entry["record"])
    if len(tasks) != 17:
        raise ValueError("Missing histories")
    return tasks, limits


def initial(args, job, step, record):
    obj = SimpleNamespace(initial=args.initial, restarted=args.restarted, root=args.releases)
    _, folder, rotor, start = s.setup(job, obj)
    changed = p.positions(folder, step + ".bin", record, len(start))
    za, zb = job[-2], record
    z = rotor.atoms.numbers
    a, b = start[:, :3], changed[:, :3]
    refs = (za["energy_eV"], zb["energy_eV"])
    if (
        rr.label(rr.measure(z, a, b, a, *refs, refs[0])) != "A"
        or rr.label(rr.measure(z, a, b, b, *refs, refs[1])) != "B"
    ):
        raise ValueError("Indistinct zeros")
    return rotor, a, b, refs


def advance(args, engine, folder, rotor, j, frame, metric, start, load, stem, a, b, refs):
    path = folder / (stem + ".bin")
    try:
        _, rec = p.original.reading(
            engine, args.library, frame, metric, start[frame.order], load, path
        )
    except ValueError as exc:
        if str(exc) not in s.lab.FAILURES or path.is_symlink() or path.exists():
            raise
        return None, dict(failure=str(exc), record=None, audit=None, relative=None)
    z = rotor.atoms.numbers
    yf = p.positions(folder, path.name, rec, len(z))
    checked = p.free_states.compare(z, rotor.atoms.xyz, j, rec, yf, start)
    checked.update(p.inspect(engine, args.library, rotor, rec, yf))
    y = yf[:, :3]
    rel = rr.measure(z, a, b, y, *refs, rec["energy_eV"])
    return y, dict(failure=None, record=rec, audit=checked, relative=rel)


def run_one(request):
    uid, task, limits, args = request
    job, step, record = task
    folder = args.root / args.phase / uid
    if folder.is_symlink():
        raise ValueError("Unexpected reference")
    folder.mkdir(exist_ok=True, mode=0o700)
    rotor, a, b, refs = initial(args, job, step, record)
    engine = p.rig.Simulator.local()
    spec = rr.schedule(step)
    frames = {j: p.model.Fixture.build(rotor, j) for j, _ in spec.values()}
    metric = p.scale.metric(frames[min(frames)])
    branches = {}
    for name in reversed(spec) if args.phase == "repeat" else spec:
        j, loads = spec[name]
        start = b
        steps = []
        for i, load in enumerate(loads):
            stem = f"{j}.{name}.{i}"
            start, info = advance(
                args, engine, folder, rotor, j, frames[j], metric, start, load, stem, a, b, refs
            )
            row = dict(sector=j, load=load, **info)
            steps.append(row)
            if rr.status(row, limits) in ("unresolved", "damaged", "stopped"):
                break
        branches[name] = steps
    ordered = {name: branches[name] for name in spec}
    rr.grade(step, ordered, limits)
    p.rig.save(folder / "receipt.json", encode(ordered))
    validate(folder, ordered, args.root / "measure" / uid if args.phase == "repeat" else None)
    return uid, len([v for seq in branches.values() for v in seq if v["record"]])


def validate(folder, data, prior=None):
    files = {"receipt.json": hashlib.sha256(encode(data)).hexdigest()}
    for name, steps in data.items():
        for i, item in enumerate(steps):
            if item["failure"] is None:
                files[f"{item['sector']}.{name}.{i}.bin"] = item["record"]["state_sha256"]
    for path in [folder] + ([prior] if prior else []):
        if path.is_symlink() or {k.name for k in path.iterdir()} != set(files):
            raise ValueError("Missing state")
        for name, pin in files.items():
            if (path / name).is_symlink() or digest(path / name) != pin:
                raise ValueError("Different state or receipt")


def run(args, tasks, limits):
    if not 1 <= args.workers <= 4 or not args.library or digest(args.library) != p.original.LIBRARY:
        raise ValueError("Expected the pinned library and 1 to 4 workers")
    if args.root.is_symlink() or any(
        args.root.resolve() == f.resolve() for f in [args.initial, args.restarted, args.releases]
    ):
        raise ValueError("Need a separate destination")
    args.root.mkdir(exist_ok=True, parents=True, mode=0o700)
    space(args.root, args.reserve_gb, 210_000_000)
    top = args.root / args.phase
    if top.is_symlink():
        raise ValueError("Unexpected phase folder")
    if args.phase == "repeat":
        inventory(args.root / "measure", tasks)
    top.mkdir(exist_ok=True, mode=0o700)
    keys = list(tasks) if args.phase == "measure" else list(reversed(tasks))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        batch = [(key, tasks[key], limits, args) for key in keys]
        for i, (uid, saved) in enumerate(pool.map(run_one, batch), 1):
            print(args.phase, i, len(tasks), uid, saved, flush=True)
    inventory(top, tasks)


def space(folder, reserve, n):
    if (
        not math.isfinite(reserve)
        or reserve < 1
        or shutil.disk_usage(folder).free < reserve * 1e9 + n
    ):
        raise ValueError("Insufficient space")


def inventory(folder, tasks):
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != set(tasks):
        raise ValueError("Changed pulse inventory")


def collect(args, tasks, limits):
    for mode in ("measure", "repeat"):
        inventory(args.root / mode, tasks)
    data = {}
    for uid, (_, step, _) in tasks.items():
        folder = args.root / "repeat" / uid
        row = json.loads(g.audit.regular(folder / "receipt.json"))
        rr.grade(step, row, limits)
        validate(folder, row, args.root / "measure" / uid)
        data[uid] = row
    return data


def summarize(data, tasks, limits, raw_pin):
    if set(data) != set(tasks):
        raise ValueError("Changed selection")
    outcomes = {}
    for uid, (job, step, prior) in tasks.items():
        verdict = rr.grade(step, data[uid], limits)
        for arm in data[uid].values():
            for row in arm:
                if row["failure"] is None:
                    for label, ref in [("A", job[-2]), ("B", prior)]:
                        if (
                            row["relative"]["from_" + label + "_eV"]
                            != row["record"]["energy_eV"] - ref["energy_eV"]
                        ):
                            raise ValueError("Changed reference energy")
        outcomes[uid] = dict(
            step=step, initial=job[-2]["state_sha256"], changed=prior["state_sha256"], **verdict
        )
    return dict(
        version="rim-reversal-1",
        study=PIN,
        raw=raw_pin,
        source=digest(Path(__file__)),
        analysis=digest(Path(rr.__file__)),
        counts=rr.totals(outcomes),
        trials=outcomes,
    )


def archive(args, tasks, limits):
    record = args.phase == "pack"
    data = None if args.phase == "check" else collect(args, tasks, limits)
    if RAW.is_symlink() or RESULT.is_symlink():
        raise ValueError("Unexpected output link")
    if record:
        raw = encode(data)
        if len(raw) > CAP:
            raise ValueError("Oversized record")
        space(RAW.parent, args.output_reserve_gb, 2 * CAP)
        p.rig.save(RAW, gzip.compress(raw, compresslevel=6, mtime=0))
    with gzip.open(RAW, "rb") as f:
        payload = f.read(CAP + 1)
    if (
        len(payload) > CAP
        or payload != encode(json.loads(payload))
        or (data is not None and encode(data) != payload)
    ):
        raise ValueError("Changed pulse results")
    report = summarize(json.loads(payload), tasks, limits, digest(RAW))
    g.audit.output(RESULT, record, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "measure", "repeat", "pack", "verify", "check"))
    parser.add_argument("--initial", type=Path, default=s.lab.FOLDER)
    parser.add_argument("--restarted", type=Path, default=s.other.FOLDER)
    parser.add_argument("--releases", type=Path, default=s.ROOT)
    parser.add_argument("--root", type=Path, default=Path("runs/rim-reversal"))
    parser.add_argument("--library", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reserve-gb", type=float, default=1)
    parser.add_argument("--output-reserve-gb", type=float, default=1)
    args = parser.parse_args()
    tasks, limits = resolve()
    if args.phase == "plan":
        for uid, (job, step, rec) in tasks.items():
            initial(args, job, step, rec)
            print(uid, step, rec["state_sha256"])
    elif args.phase in ("measure", "repeat"):
        run(args, tasks, limits)
    else:
        archive(args, tasks, limits)


if __name__ == "__main__":
    main()
