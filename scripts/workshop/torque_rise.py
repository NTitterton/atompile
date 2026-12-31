"""Test a motor command on four preselected machines without moving either shaft."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import torque_rise as api
from atompile.fetch import digest
from nanollm.workshop import torque_rise as solver

if __package__:
    from . import start_angle as seats
else:
    import start_angle as seats

encode, store, op, f = seats.encode, seats.store, seats.op, seats.f
motion, hash_of, PHASES = seats.motion, seats.hash_of, seats.PHASES
RULE = Path("configs/torque-rise.json")
OUT = Path("reports/torque-rise.json")
RAW = Path("reports/torque-rise.json.gz")
LIMIT = 150_000


def prepare(simulate):
    cfg = op.cycles.s.validate(RULE, api.PIN)
    api.validate(cfg)
    src = cfg["sources"]
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in src.items()):
        raise ValueError("Changed launch controls")
    inputs = seats.prepare(simulate)
    scans = seats.locked(inputs, src[str(seats.PLAN)])
    earlier, expected = seats.prior(inputs, src[str(seats.exchange.OUT)])
    for (name, j, step, start), r in expected.items():
        if (
            r["initial_phase_teeth"] != scans[name][j]["equilibria"][0]
            or not r["cold"]
            or r["status"] != "completed"
        ):
            raise ValueError("Expected the original unloaded start")
        rig, case = seats.request(inputs, (name, j, step, start))
        f.rows.check(rig, case, f.mode(step), "torque", r)
    identity = dict(
        version=cfg["version"],
        protocol=api.PIN,
        angles=src[str(seats.PLAN)],
        exchange=src[str(seats.exchange.OUT)],
        source=hash_of(inputs.record),
        runner=digest(Path(__file__)),
        scoring=digest(Path(api.__file__)),
        solver=digest(Path(solver.__file__)),
    )
    return inputs, earlier, expected, identity


def control(inputs, expected):
    """Exercise the new playback route only at the two original unit commands."""
    for step, state in zip(motion.PANELS, api.COLD, strict=True):
        key = (api.PRIMARY, 0, step, state)
        rig, case = seats.request(inputs, key)
        pair, mount, req = f.rows.setup(rig, case, f.mode(step))
        mesh, *_ = f.rows.duty.prepare(pair, mount, req)
        source = expected[key]
        trace = solver.drive(mesh, source, "step")
        row = solver.record(trace, "step", source)
        api.check("step", source, row)
        control, ref = solver.torque.run(pair, mount, req, pitches=16, cold=True, record=True)
        if encode(control) != encode(source) or not (ref == trace[:, :14]).all():
            raise ValueError("Different control trajectory")
        print(step, state, row["trace"], len(ref))


def path(root, phase, key):
    if root.is_symlink() or (root / phase).is_symlink() or key not in seats.jobs(phase):
        raise ValueError("Invalid traversal or destination")
    return root / phase / (".".join(map(str, key)) + ".json.gz")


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


def run(args, inputs, expected, run_id):
    tasks = seats.jobs(args.phase)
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
                *seats.request(inputs, key), key[2], expected[key], reverse=again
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
        planned = {path(root, phase, k).name for k in seats.jobs(phase)}
        if planned != {p.name for p in (root / phase).iterdir()}:
            raise ValueError("Changed group set")
    return [dict(key=list(k), rows=repeated(root, k, run_id)) for k in seats.jobs(PHASES[0])]


def evaluate(records, earlier, expected):
    methods = {
        name: {m: {s: {} for s in motion.PANELS} for m in api.PROFILES} for name in api.NAMES
    }
    detail = {name: {s: [] for s in motion.PANELS} for name in api.NAMES}
    count = steps = 0
    for key, group in zip(seats.jobs(PHASES[0]), records, strict=True):
        name, j, s, d = key
        rows = group["rows"]
        if (
            set(group) != {"key", "rows"}
            or encode(key) != encode(group["key"])
            or set(rows) != set(api.PROFILES)
        ):
            raise ValueError("Incomplete or relabeled launch group")
        base = expected[key]
        initial = rows["step"]["peak"]
        for m, row in rows.items():
            data = row["result"]
            if (
                set(data) != set(rows["step"]["result"])
                or m == "step"
                and any(data[k] != base[k] for k in data)
            ):
                raise ValueError("Different step launch")
            if any(row["peak"][k] != initial[k] for k in ("initial_gap", "initial_eV")):
                raise ValueError("Different initial contact")
            methods[name][m][s][j, "torque", d] = api.check(m, base, row)
            count += 1
            steps += data["steps"]
        detail[name][s].append(rows)
    if count != api.ATTEMPTS:
        raise ValueError("Incomplete panel")
    return dict(
        attempts=count,
        repeated=count,
        steps=steps,
        grades={k: api.grade(earlier[k], v) for k, v in methods.items()},
        diagnostics={
            k: {s: api.diagnostics(rows) for s, rows in table.items()}
            for k, table in detail.items()
        },
    )


def archive(args, earlier, expected, identity):
    create = args.phase == "record"
    if any(p.is_symlink() or create and p.exists() for p in (OUT, RAW)):
        raise ValueError("Use fresh output paths")
    records = (
        store.read(RAW, store.LIMIT)
        if args.phase == "check"
        else collect(args.root, hash_of(identity))
    )
    report = evaluate(records, earlier, expected)
    if create:
        f.budget(OUT.parent, args.output_reserve_gb, 20_000_000)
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
    p.add_argument("--root", type=Path, default=Path("runs/torque-rise"))
    p.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    args = p.parse_args()
    simulate = args.phase == "control" or args.phase in PHASES
    inputs, earlier, expected, identity = prepare(simulate)
    print("Protocol", hash_of(identity), flush=True)
    if args.phase == "control":
        control(inputs, expected)
    elif simulate:
        run(args, inputs, expected, hash_of(identity))
    else:
        archive(args, earlier, expected, identity)


if __name__ == "__main__":
    main()
