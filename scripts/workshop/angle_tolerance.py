"""Change the initial alignment, then run a steady motor for three continuous intervals."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import angle_tolerance as api
from atompile.fetch import digest
from nanollm.workshop import angle_tolerance as solver

if __package__:
    from . import start_angle as seats
else:
    import start_angle as seats

encode, store, op, f = seats.encode, seats.store, seats.op, seats.f
motion, hash_of, PHASES = seats.motion, seats.hash_of, seats.PHASES
RULE = Path("configs/angle-tolerance.json")
OUT = Path("reports/angle-tolerance.json")
RAW = Path("reports/angle-tolerance.json.gz")
LIMIT = 180_000


def jobs(phase):
    rows = [key for key in seats.jobs(phase) if key[0] in api.NAMES]
    if len(rows) * len(api.ANGLES) != api.ATTEMPTS:
        raise ValueError("Different panel")
    return rows


def prepare(simulate):
    cfg = op.cycles.s.validate(RULE, api.PIN)
    api.validate(cfg)
    src = cfg["sources"]
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in src.items()):
        raise ValueError("Changed launch controls")
    inputs = seats.prepare(simulate)
    scans = seats.locked(inputs, src[str(seats.PLAN)])
    prior = op.cycles.s.validate(seats.OUT, src[str(seats.OUT)])
    bundle = store.read(seats.RAW, store.LIMIT)
    if prior["payload"] != hash_of(bundle) or prior["archive"] != digest(seats.RAW):
        raise ValueError("Original launch records changed")
    expected = {}
    for key, item in zip(seats.jobs(PHASES[0]), bundle["groups"], strict=True):
        if list(key) != item["key"]:
            raise ValueError("Wrong launch group")
        name, j, s, d = key
        if name not in api.NAMES:
            continue
        if inputs.record["drawings"][name]["mass_mDa"] != cfg["mass_mDa"][name]:
            raise ValueError("Wrong mass")
        rig, case = seats.request(inputs, key)
        known = item["rows"]
        for m in ("unloaded", "middle"):
            f.rows.check(rig, case, f.mode(s), "torque", known[m]["result"])
        expected[key] = {m: known[m] for m in ("unloaded", "middle")}
    paths = {}
    choices = {}
    for n in api.NAMES:
        for j in range(api.POS):
            mark = scans[n][j]
            fixed = bundle["paths"][mark["sha256"]]
            eq = mark["equilibria"]
            rig, case = seats.request(inputs, (n, j, api.PANELS[0], api.COLD[0]))
            arcs = solver.arcs(rig, case, eq)
            pos = solver.inspect(eq, arcs)
            for label in ("unloaded", "middle"):
                if arcs[label] != fixed["paths"][pos[label][0].hex()]:
                    raise ValueError("Changed preparation arc")
            choices[n, j] = pos
            if str(j) in paths and paths[str(j)] != arcs:
                raise ValueError("Different contact surfaces")
            paths[str(j)] = arcs
    identity = dict(
        version=cfg["version"],
        protocol=api.PIN,
        source=src[str(seats.OUT)],
        paths=hash_of(paths),
        runner=digest(Path(__file__)),
        scoring=digest(Path(api.__file__)),
        solver=digest(Path(solver.__file__)),
    )
    return inputs, expected, choices, paths, identity


def control(inputs, expected, choices):
    """Check the original window only. Do not inspect any previously unrun launches."""
    for step, state, label in zip(motion.PANELS, api.COLD, ("unloaded", "middle"), strict=True):
        key = (api.NAMES[0], 0, step, state)
        rig, case = seats.request(inputs, key)
        pair, mount, req = f.rows.setup(rig, case, f.mode(step))
        mesh, *_ = f.rows.duty.prepare(pair, mount, req)
        values = expected[key][label]["result"]
        params = solver.parameters(mesh, values)[:14]
        trace = solver.torque.integrate(mesh, params, values["requested_steps"])
        record = solver.record(trace, values)
        first = record["initial"]
        (part,) = record["intervals"]
        api.window(values, first, part, mesh.follower.inertia)
        if (
            any(values[k] != v for k, v in part["result"].items())
            or choices[key[:2]][label][0] != params[6]
        ):
            raise ValueError("Different original window")
        print(step, state, label, record["trace"], len(trace))


def path(root, phase, key):
    if root.is_symlink() or (root / phase).is_symlink() or key not in jobs(phase):
        raise ValueError("Invalid traversal or destination")
    return root / phase / (".".join(map(str, key)) + ".json.gz")


def read(root, phase, key, run_id):
    obj = store.read(path(root, phase, key), LIMIT)
    if encode(obj) != encode(dict(run=run_id, phase=phase, key=key, rows=obj["rows"])) or set(
        obj["rows"]
    ) != set(api.ANGLES):
        raise ValueError("Changed launch order, motor profiles or instructions")
    return obj["rows"]


def repeated(root, key, run_id):
    a, b = (read(root, p, key, run_id) for p in PHASES)
    if encode(a) != encode(b):
        raise ValueError("Different repeat measurement")
    return a


def run(args, inputs, expected, choices, run_id):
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
                *seats.request(inputs, key), key[2], expected[key], choices[key[:2]], reverse=again
            )
            store.save(p, dict(run=run_id, phase=args.phase, key=key, rows=attempts), LIMIT)
        rows = (
            repeated(args.root, key, run_id) if again else read(args.root, args.phase, key, run_id)
        )
        return sum(part["result"]["steps"] for v in rows.values() for part in v["intervals"])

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


def evaluate(records, inputs, expected, choices):
    methods = {n: {a: {s: {} for s in api.PANELS} for a in api.ANGLES} for n in api.NAMES}
    extremes = {n: {a: [0.0] * api.WINDOWS for a in api.ANGLES} for n in api.NAMES}
    count = steps = 0
    for key, group in zip(jobs(PHASES[0]), records, strict=True):
        name, j, step, d = key
        rows = group["rows"]
        if (
            set(group) != {"key", "rows"}
            or encode(key) != encode(group["key"])
            or set(rows) != set(api.ANGLES)
        ):
            raise ValueError("Wrong angle group")
        base = expected[key]
        source = base["unloaded"]["result"]
        inertia = inputs.meshes[name].follower.inertia
        if source["initial_phase_teeth"] != choices[name, j]["unloaded"][0]:
            raise ValueError("Wrong neutral phase")
        for method, row in rows.items():
            grades = api.check(source, *choices[name, j][method], row, inertia, base.get(method))
            methods[name][method][step][j, d] = grades
            count += 1
            peaks = extremes[name][method]
            for i, interval in enumerate(row["intervals"]):
                met = interval["result"]
                steps += met["steps"]
                peaks[i] = max(peaks[i], met["peak_reaction_nn"])
    if count != api.ATTEMPTS:
        raise ValueError("Incomplete launches")
    return dict(
        attempts=count,
        repeated=count,
        steps=steps,
        grades={name: api.summarize(t) for name, t in methods.items()},
        peak_nN_by_window=extremes,
    )


def archive(args, inputs, expected, choices, paths, identity):
    create = args.phase == "record"
    if any(p.is_symlink() or create and p.exists() for p in (OUT, RAW)):
        raise ValueError("Use fresh outputs")
    if args.phase == "check":
        obj = store.read(RAW, store.LIMIT)
        if set(obj) != {"paths", "groups"} or hash_of(obj["paths"]) != identity["paths"]:
            raise ValueError("Changed scans")
    else:
        obj = dict(paths=paths, groups=collect(args.root, hash_of(identity)))
    report = evaluate(obj["groups"], inputs, expected, choices)
    if create:
        f.budget(OUT.parent, args.output_reserve_gb, 22_000_000)
        store.save(RAW, obj, store.LIMIT)
    if args.phase != "check" and encode(obj) != encode(store.read(RAW, store.LIMIT)):
        raise ValueError("Different archive")
    doc = dict(**identity, archive=digest(RAW), payload=hash_of(obj), **report)
    op.write_once(OUT, encode(doc), not create)
    print(digest(OUT), report["attempts"], report["steps"])
    for name, res in report["grades"].items():
        print(
            name, {m: [v["passes"] for v in values] for m, values in res["through_window"].items()}
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("control", *PHASES, "record", "verify", "check"))
    p.add_argument("--root", type=Path, default=Path("runs/angle-tolerance"))
    p.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    args = p.parse_args()
    simulate = args.phase == "control" or args.phase in PHASES
    inputs, expected, choices, paths, identity = prepare(simulate)
    print("Protocol", hash_of(identity), flush=True)
    if args.phase == "control":
        control(inputs, expected, choices)
    elif simulate:
        run(args, inputs, expected, choices, hash_of(identity))
    else:
        archive(args, inputs, expected, choices, paths, identity)


if __name__ == "__main__":
    main()
