"""Test the original and recalibrated commands on rigid wheels after isolated relaxation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from atompile import prepared_launch as api
from atompile.fetch import digest
from nanollm.workshop import prepared_launch as solver

if __package__:
    from . import angle_tolerance as earlier
    from . import contact_preparation as frozen
else:
    import angle_tolerance as earlier
    import contact_preparation as frozen

encode, store, op, f = earlier.encode, earlier.store, earlier.op, earlier.f
hash_of, PHASES, jobs = earlier.hash_of, earlier.PHASES, earlier.jobs
RULE = Path("configs/prepared-launch.json")
PLAN = Path("reports/prepared-seats.json")
ARCS = Path("reports/prepared-seats.json.gz")
REPORT = Path("reports/prepared-launch.json")
RESULTS = Path("reports/prepared-launch.json.gz")
LIMIT = 230_000


def prepare(args):
    cfg = op.cycles.s.validate(RULE, api.PIN)
    api.validate(cfg)
    for key, pin in cfg["inputs"].items():
        if Path(key).is_symlink() or digest(Path(key)) != pin:
            raise ValueError("Changed prepared launch source " + key)
    original, old, choices, _, _ = earlier.prepare(args.phase in (*PHASES, "scan", "repeat-scan"))
    prior = op.cycles.s.validate(earlier.OUT, cfg["inputs"][str(earlier.OUT)])
    if prior["archive"] != digest(earlier.RAW):
        raise ValueError("Different original launch data")
    db, env, header = frozen.base(SimpleNamespace(phase="frozen", folder=args.folder))
    if db.sha256 != cfg["atompile"]:
        raise ValueError("Different Peak Contacts tables")
    records = frozen.read_first(env, header)
    pairs = {}
    shapes = {}
    for name in api.NAMES:
        pair = original.meshes[name]
        pairs[name] = solver.new_mesh(pair, name, env["points"][name, cfg["isolated_span_A"]])
        shapes[name] = dict(drawing=solver.moments(pair), isolated=solver.moments(pairs[name]))
    controls = solver.cross_check(cfg, env["rows"], records, pairs)
    identity = dict(
        version=cfg["version"],
        protocol=api.PIN,
        manifest=db.sha256,
        earlier=cfg["inputs"][str(earlier.OUT)],
        prepared=cfg["inputs"][str(frozen.FROZEN)],
        runner=digest(Path(__file__)),
        scoring=digest(Path(api.__file__)),
        solver=digest(Path(solver.__file__)),
        shapes=shapes,
        controls=controls,
    )
    return SimpleNamespace(
        inputs=replace(original, meshes=pairs),
        prior=prior,
        old=old,
        choices=choices,
        identity=identity,
    )


def arrangement(env, key):
    rig, case = earlier.seats.request(env.inputs, key)
    mesh, _, _, clock = solver.setup(rig, case, key[2])
    pair = env.angles[key[:2]]
    previous = env.old[key]["unloaded"]["result"]
    request = solver.control(mesh, previous, clock, pair["unloaded"][0])
    return mesh, request, pair


def seat_key(name, j):
    return name + "/" + str(j)


def seats(env, args):
    fresh = args.phase == "scan"
    keys = [(name, j) for name in api.NAMES for j in range(api.base.POS)]
    pin = {k: env.choices[k]["middle"][0] for k in keys}
    if args.phase in ("scan", "repeat-scan"):
        book = {}
        for name, j in keys if fresh else reversed(keys):
            command = (name, j, api.base.PANELS[0], api.base.COLD[0])
            book[seat_key(name, j)] = solver.scan(
                *earlier.seats.request(env.inputs, command), pin[name, j]
            )
        if fresh:
            f.budget(ARCS.parent, args.output_reserve_gb, store.LIMIT)
            store.save(ARCS, book, store.LIMIT)
        if encode(book) != encode(store.read(ARCS, store.LIMIT)):
            raise ValueError("Prepared arcs did not repeat")
    else:
        book = store.read(ARCS, store.LIMIT)
    if set(book) != {seat_key(*k) for k in keys}:
        raise ValueError("Unexpected set of starts")
    env.angles = {}
    summary = {}
    for name, j in keys:
        k = seat_key(name, j)
        row = book[k]
        choices = api.inspect(row, pin[name, j])
        env.angles[name, j] = choices
        errors = row["missing"]
        if not set(errors.values()) <= set(solver.seats.duty.UNSEATED):
            raise ValueError("Unexpected solver status")
        angles = {
            m: None if value[0] is None else value[0] * api.base.DEGREES
            for m, value in choices.items()
        }
        summary[k] = dict(
            equilibria=row["equilibria"],
            missing=errors,
            angles_deg=angles,
            old_middle_pitch=pin[name, j],
            old_middle_deg=pin[name, j] * api.base.DEGREES,
            setup={m: value[2] for m, value in choices.items()},
        )
    doc = dict(**env.identity, payload=hash_of(book), archive=digest(ARCS), positions=summary)
    op.write_once(PLAN, encode(doc), not fresh)
    env.plan = digest(PLAN)
    print(
        "Prepared",
        env.plan,
        "missing",
        sum(len(v["missing"]) for v in summary.values()),
        "maximum error",
        env.identity["controls"]["max_field_error"],
        flush=True,
    )
    return doc


def path(root, phase, key):
    if root.is_symlink() or (root / phase).is_symlink() or key not in jobs(phase):
        raise ValueError("Invalid traversal or destination")
    return root / phase / (".".join(map(str, key)) + ".json.gz")


def read(root, phase, key, run_id):
    obj = store.read(path(root, phase, key), LIMIT)
    if encode(obj) != encode(dict(run=run_id, phase=phase, key=key, rows=obj["rows"])) or set(
        obj["rows"]
    ) != set(api.METHODS):
        raise ValueError("Changed launch order, motor profiles or instructions")
    return obj["rows"]


def repeated(root, key, run_id):
    a, b = (read(root, p, key, run_id) for p in PHASES)
    if encode(a) != encode(b):
        raise ValueError("Different repeat measurement")
    return a


def collect(root, run_id):
    if root.is_symlink() or {p.name for p in root.iterdir()} != set(PHASES):
        raise ValueError("Expected both traversals")
    for phase in PHASES:
        planned = {path(root, phase, k).name for k in jobs(phase)}
        if planned != {p.name for p in (root / phase).iterdir()}:
            raise ValueError("Changed group set")
    return [dict(key=list(k), rows=repeated(root, k, run_id)) for k in jobs(PHASES[0])]


def steps_in(rows):
    return sum(
        w["result"]["steps"] for row in rows.values() if row is not None for w in row["intervals"]
    )


def run(args, env):
    tasks = jobs(args.phase)
    root = args.root
    folder = path(root, args.phase, tasks[0]).parent
    again = args.phase == PHASES[1]
    if not again and (root / PHASES[1]).exists():
        raise ValueError("Cannot add starts after the repeat")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    f.budget(root, args.reserve_gb, LIMIT * len(tasks) + 16_000_000)

    def visit(key):
        p = path(root, args.phase, key)
        if not p.exists():
            if again:
                read(root, PHASES[0], key, env.plan)
            f.budget(root, args.reserve_gb, 16_000_000)
            rows = solver.measure(*arrangement(env, key), again=again)
            store.save(p, dict(run=env.plan, phase=args.phase, key=key, rows=rows), LIMIT)
        complete = repeated(root, key, env.plan) if again else read(root, args.phase, key, env.plan)
        return steps_in(complete)

    n = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, total in enumerate(pool.map(visit, tasks), 1):
            n += total
            if not i % 4:
                print(args.phase, i, "of", len(tasks), "groups", n, "steps", flush=True)


def evaluate(env, records):
    methods = {n: {m: {s: {} for s in api.base.PANELS} for m in api.METHODS} for n in api.NAMES}
    count = steps = ran = 0
    for key, group in zip(jobs(PHASES[0]), records, strict=True):
        n, j, s, d = key
        rows = group["rows"]
        if (
            set(group) != {"key", "rows"}
            or group["key"] != list(key)
            or set(rows) != set(api.METHODS)
        ):
            raise ValueError("Different settings or launch order")
        mesh, source, choices = arrangement(env, key)
        steps += steps_in(rows)
        for method, row in rows.items():
            grades = api.score(row, choices[method], source, mesh.follower.inertia)
            methods[n][method][s][j, d] = grades
            count += 1
            ran += int(row is not None)
    if count != 1024 or not 0 <= steps <= 1_032_192_000:
        raise ValueError("Incomplete or excessive motion panel")
    grades = {n: api.summarize(panel, env.prior["grades"][n]) for n, panel in methods.items()}
    return dict(
        positions=env.plan, attempts=count, integrated=ran, steps=steps, traversals=2, grades=grades
    )


def report(args, env):
    create = args.phase == "record"
    records = (
        store.read(RESULTS, store.LIMIT) if args.phase == "check" else collect(args.root, env.plan)
    )
    stats = evaluate(env, records)
    if create:
        f.budget(REPORT.parent, args.output_reserve_gb, store.LIMIT)
        store.save(RESULTS, records, store.LIMIT)
    if encode(records) != encode(store.read(RESULTS, store.LIMIT)):
        raise ValueError("Different launch archive")
    doc = dict(**env.identity, archive=digest(RESULTS), payload=hash_of(records), **stats)
    op.write_once(REPORT, encode(doc), not create)
    print(digest(REPORT), stats["integrated"], stats["steps"])
    for name, res in stats["grades"].items():
        print(name, {k: v["after"] for k, v in res["paired"].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase", choices=("scan", "repeat-scan", "validate", *PHASES, "record", "verify", "check")
    )
    p.add_argument("--root", type=Path)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--seats")
    p.add_argument("--workers", type=int, choices=range(1, 11), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=8)
    args = p.parse_args()
    if args.phase in (*PHASES, "record", "verify") and args.root is None:
        p.error("Need a launch directory")
    for phase, files in (("scan", (PLAN, ARCS)), ("record", (REPORT, RESULTS))):
        if any(f.is_symlink() or (args.phase == phase and f.exists()) for f in files):
            p.error("Use unused regular output paths")
    env = prepare(args)
    seats(env, args)
    if args.phase in ("scan", "repeat-scan", "validate"):
        return
    if args.seats != env.plan:
        p.error("Pin the prepared gear measurements with --seats")
    if args.phase in PHASES:
        run(args, env)
    else:
        report(args, env)


if __name__ == "__main__":
    main()
