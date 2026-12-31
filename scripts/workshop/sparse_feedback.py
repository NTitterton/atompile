"""Check timed shaft readings and delayed speed control on three rigid gears."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import sparse_feedback as api
from atompile.fetch import digest
from nanollm.workshop import sparse_feedback as solver

if __package__:
    from . import startup_feedback as fast
else:
    import startup_feedback as fast

seats = fast.seats
encode, store, op, f = seats.encode, seats.store, seats.op, seats.f
motion, hash_of, PHASES = seats.motion, seats.hash_of, seats.PHASES
RULE = Path("configs/sparse-feedback.json")
OUT = Path("reports/sparse-feedback.json")
RAW = Path("reports/sparse-feedback.json.gz")
LIMIT = 500_000


path, jobs = fast.path, fast.jobs


def prepare(simulate):
    cfg = op.cycles.s.validate(RULE, api.PIN)
    api.validate(cfg)
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["sources"].items()):
        raise ValueError("Changed controller or reference file")
    inputs, earlier, expected, prior = fast.prepare(simulate)
    doc = op.cycles.s.validate(fast.SIGNAL, cfg["sources"][str(fast.SIGNAL)])
    signal = fast.validate_signal(doc, expected, prior)
    identity = dict(
        version=cfg["version"],
        protocol=api.PIN,
        prior=hash_of(prior),
        source=cfg["sources"][str(fast.OUT)],
        runner=digest(Path(__file__)),
        scoring=digest(Path(api.__file__)),
        solver=digest(Path(solver.__file__)),
    )
    return inputs, earlier, expected, identity, signal


def pilot(inputs, expected, signal):
    """Check the four 12 ps controllers on the known Cut 33 development start."""
    key = api.fb.TRAIN
    source = expected[key]
    rig, case = seats.request(inputs, key)
    pair, mount, req = f.rows.setup(rig, case, f.mode(key[2]))
    mesh, *_ = f.rows.duty.prepare(pair, mount, req)
    for name in ("every12", "driver12", "delayed12", "clock12"):
        trace, tape = solver.drive(mesh, source, name, signal)
        row = fast.solver.record(trace, tape, "frozen", source)
        api.check(name, source, row, signal)
        print(
            name, "commands", len(tape[: api.fb.SAMPLES : api.width(name)]), "digest", row["trace"]
        )
        del trace


def read(root, phase, key, run_id):
    obj = store.read(path(root, phase, key), LIMIT)
    if encode(obj) != encode(dict(run=run_id, phase=phase, key=key, rows=obj["rows"])) or set(
        obj["rows"]
    ) != set(api.PROFILES):
        raise ValueError("Changed launch order, motor profiles or instructions")
    return obj["rows"]


def repeated(root, key, run_id):
    a, b = (read(root, p, key, run_id) for p in PHASES)
    if encode(a) != encode(b):
        raise ValueError("Different repeat measurement")
    return a


def run(args, inputs, expected, run_id, signal):
    tasks = jobs(args.phase)
    folder = path(args.root, args.phase, tasks[0]).parent
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    f.budget(args.root, args.reserve_gb, LIMIT * len(tasks) + 16_000_000)
    again = args.phase == PHASES[1]

    def visit(key):
        p = path(args.root, args.phase, key)
        if not p.exists():
            if again:
                read(args.root, PHASES[0], key, run_id)
            f.budget(args.root, args.reserve_gb, 16_000_000)
            attempts = solver.measure(
                *seats.request(inputs, key), key[2], expected[key], signal, reverse=again
            )
            store.save(p, dict(run=run_id, phase=args.phase, key=key, rows=attempts), LIMIT)
        rows = (
            repeated(args.root, key, run_id) if again else read(args.root, args.phase, key, run_id)
        )
        return sum(v["result"]["steps"] for v in rows.values())

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        count = 0
        for i, total in enumerate(pool.map(visit, tasks), 1):
            count += total
            if not i % 8:
                print(args.phase, i, "of", len(tasks), "groups", count, "steps", flush=True)


def collect(root, run_id):
    if root.is_symlink() or {p.name for p in root.iterdir()} != set(PHASES):
        raise ValueError("Expected both traversals")
    for phase in PHASES:
        planned = {path(root, phase, k).name for k in jobs(phase)}
        if planned != {p.name for p in (root / phase).iterdir()}:
            raise ValueError("Changed group set")
    return [dict(key=list(k), rows=repeated(root, k, run_id)) for k in jobs(PHASES[0])]


def evaluate(records, earlier, expected, signal):
    reference = store.read(fast.RAW, store.LIMIT)
    methods = {
        k: {m: {s: {} for s in motion.PANELS} for m in ("step", "live", *api.PROFILES)}
        for k in api.NAMES
    }
    detail = {k: {s: [] for s in motion.PANELS} for k in api.NAMES}
    count = steps = 0
    for key, group, old in zip(jobs(PHASES[0]), records, reference, strict=True):
        name, j, s, d = key
        rows = group["rows"]
        if (
            set(group) != {"key", "rows"}
            or encode(key) != encode(group["key"])
            or encode(key) != encode(old["key"])
            or set(rows) != set(api.PROFILES)
        ):
            raise ValueError("Incomplete or relabeled timed launch group")
        base = expected[key]
        controls = {m: old["rows"][m] for m in ("step", "live")}
        initial = controls["step"]["peak"]
        for m, row in controls.items():
            methods[name][m][s][j, "torque", d] = api.fb.check(m, base, row, signal)
        for m, row in rows.items():
            data = row["result"]
            if set(data) != set(controls["step"]["result"]) or any(
                row["peak"][k] != initial[k] for k in ("initial_gap", "initial_eV")
            ):
                raise ValueError("Different measurement or initial contact")
            methods[name][m][s][j, "torque", d] = api.check(m, base, row, signal)
            count += 1
            steps += data["steps"]
        detail[name][s].append({**controls, **rows})
    if count != api.ATTEMPTS:
        raise ValueError("Incomplete panel")
    grades = {k: api.grade(earlier[k], v) for k, v in methods.items()}
    return dict(
        primary=grades[api.fb.PRIMARY]["retains_all"],
        attempts=count,
        repeated=count,
        steps=steps,
        grades=grades,
        diagnostics={
            k: {s: api.diagnostics(rows) for s, rows in table.items()}
            for k, table in detail.items()
        },
    )


def archive(args, earlier, expected, identity, signal):
    create = args.phase == "record"
    if any(p.is_symlink() or create and p.exists() for p in (OUT, RAW)):
        raise ValueError("Use fresh output paths")
    records = (
        store.read(RAW, store.LIMIT)
        if args.phase == "check"
        else collect(args.root, hash_of(identity))
    )
    report = evaluate(records, earlier, expected, signal)
    if create:
        f.budget(OUT.parent, args.output_reserve_gb, 85_000_000)
        store.save(RAW, records, store.LIMIT)
    if args.phase != "check" and encode(records) != encode(store.read(RAW, store.LIMIT)):
        raise ValueError("Different published archive")
    doc = dict(**identity, archive=digest(RAW), payload=hash_of(records), **report)
    op.write_once(OUT, encode(doc), not create)
    print(digest(OUT), report["attempts"], report["steps"])
    for name, res in report["grades"].items():
        print(name, {m: (r["passing"], len(r["two_way"])) for m, r in res["methods"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("control", *PHASES, "record", "verify", "check"))
    p.add_argument("--root", type=Path, default=Path("runs/sparse-feedback"))
    p.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    args = p.parse_args()
    inputs, earlier, expected, identity, signal = prepare(
        args.phase == "control" or args.phase in PHASES
    )
    if args.phase == "control":
        pilot(inputs, expected, signal)
        return
    print("Protocol", hash_of(identity), flush=True)
    if args.phase in PHASES:
        run(args, inputs, expected, hash_of(identity), signal)
    else:
        archive(args, earlier, expected, identity, signal)


if __name__ == "__main__":
    main()
