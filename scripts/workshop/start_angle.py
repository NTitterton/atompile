"""Test how five starting alignments affect cold, steady-torque launches."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from atompile import start_angle as api
from atompile.fetch import digest
from nanollm.workshop import start_angle as solver

if __package__:
    from . import exchange_drive as exchange
    from . import trim_drive as trim
else:
    import exchange_drive as exchange
    import trim_drive as trim

encode, op, store, f = exchange.encode, exchange.op, exchange.store, exchange.f
service, motion, grid = exchange.service, api.motion, api.grid
PHASES = service.PHASES
RULE = Path("configs/start-angle.json")
PLAN = Path("reports/start-angle-plan.json")
OUT = Path("reports/start-angle.json")
RAW = Path("reports/start-angle.json.gz")
LIMIT = 2_000_000


def hash_of(value):
    return hashlib.sha256(encode(value)).hexdigest()


def prepare(simulate):
    rule = op.cycles.s.validate(RULE, api.PIN)
    sources = rule["sources"]
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in sources.items()):
        raise ValueError("Changed drive, reference study or inputs")
    parents = service.prepare(simulate)
    trims = trim.prepare(simulate, sources[str(trim.bend.OUT)])
    repair = exchange.prepare(simulate)
    source = {api.PRIMARY: trims, api.TRANSFER: repair, **dict.fromkeys(api.CONTROLS, parents)}
    settings = parents.settings
    positions = parents.record["positions"]
    kernels = parents.record["kernels"]
    if any(
        q.settings != settings
        or q.record["positions"] != positions
        or q.record["kernels"] != kernels
        or q.record["nominal_pN_nm"] != grid.MIDDLE
        for q in source.values()
    ):
        raise ValueError("Different test fixture")
    grade = {n: parents.record["static"][n]["passes"] for n in api.CONTROLS}
    grade[api.PRIMARY] = trim.plan.read(trim.bend.OUT)["results"][api.PRIMARY]["successes"]
    grade[api.TRANSFER] = exchange.plan.read(exchange.child.OUT)["results"][api.TRANSFER][
        "successes"
    ]
    drawings = {n: q.record["drawings"][n] for n, q in source.items()}
    api.validate(rule, settings, drawings)
    if set(grade.values()) != {8}:
        raise ValueError("Every original static sign must pass")
    inputs = service.Inputs(
        settings,
        {n: q.meshes[n] for n, q in source.items()},
        dict(
            version=rule["version"],
            rules=api.PIN,
            drawings=drawings,
            static=grade,
            positions=positions,
            kernels=kernels,
            nominal_pN_nm=grid.MIDDLE,
            runner=digest(Path(__file__)),
            solver=digest(Path(solver.__file__)),
            scoring=digest(Path(api.__file__)),
        ),
    )
    return inputs


def request(inputs, key):
    name, j, step, start = key
    if name not in api.NAMES or step not in motion.PANELS or start not in api.COLD:
        raise ValueError("Unexpected cold start")
    tooth, _, _ = motion.indices(j)
    (case,) = (
        c for motor, label, c in service.cases(tooth) if motor == "torque" and label == start
    )
    rig = service.Rig(name, inputs.meshes[name], j)
    return rig, case


def plan(inputs):
    scans = {}
    for name in api.NAMES:
        scans[name] = []
        for j in range(motion.POSITIONS):
            rig, case = request(inputs, (name, j, motion.PANELS[0], api.COLD[0]))
            pair, mount, req = f.rows.setup(rig, case, f.mode(motion.PANELS[0]))
            geometry = solver.geometry(*f.rows.duty.prepare(pair, mount, req), req.scale)
            scans[name].append(
                dict(
                    sha256=hash_of(geometry),
                    equilibria=geometry["equilibria"],
                    missing=geometry["missing"],
                )
            )
    return dict(**inputs.record, scans=scans)


def locked(inputs, pin):
    doc = op.cycles.s.validate(PLAN, pin)
    if (
        encode(doc) != encode(dict(**inputs.record, scans=doc["scans"]))
        or set(doc["scans"]) != set(api.NAMES)
        or any(len(records) != motion.POSITIONS for records in doc["scans"].values())
    ):
        raise ValueError("Different angle plan")
    return doc["scans"]


def jobs(phase):
    if phase not in PHASES:
        raise ValueError("Expected a fresh measurement or its repeat")
    keys = [
        (n, j, s, d)
        for j, n, d, s in product(range(motion.POSITIONS), api.NAMES, api.COLD, motion.PANELS)
    ]
    if len(keys) * len(api.METHODS) != api.ATTEMPTS:
        raise ValueError("Changed attempt count")
    return keys if phase == PHASES[0] else keys[::-1]


def path(root, phase, key):
    if root.is_symlink() or (root / phase).is_symlink() or key not in jobs(phase):
        raise ValueError("Invalid group or directory")
    return root / phase / (".".join(map(str, key)) + ".json.gz")


def read(args, phase, key, scans):
    item = store.read(path(args.root, phase, key), LIMIT)
    whole = dict(plan=args.plan, phase=phase, key=list(key), scan=item["scan"], rows=item["rows"])
    pre = scans[key[0]][key[1]]
    if (
        encode(item) != encode(whole)
        or set(item["rows"]) != set(api.METHODS)
        or pre["sha256"] != hash_of(item["scan"])
        or pre["equilibria"] != item["scan"]["equilibria"]
        or pre["missing"] != item["scan"]["missing"]
    ):
        raise ValueError("Foreign group or different angle")
    return item["scan"], item["rows"]


def repeated(args, key, scans):
    a, b = (read(args, p, key, scans) for p in PHASES)
    if encode(a) != encode(b):
        raise ValueError("Repeat disagrees with first traversal")
    return a


def run(args, inputs, scans):
    root, phase = args.root, args.phase
    tasks = jobs(phase)
    path(root, phase, tasks[0]).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    f.budget(root, args.reserve_gb, 100_000_000)

    def work(key):
        dest = path(root, phase, key)
        if not dest.exists():
            if phase == PHASES[1]:
                read(args, PHASES[0], key, scans)
            f.budget(root, args.reserve_gb, 24_000_000)
            obj = solver.measure(*request(inputs, key), f.mode(key[2]), key[3])
            if hash_of(obj["scan"]) != scans[key[0]][key[1]]["sha256"]:
                raise ValueError("Setup changed after planning")
            store.save(dest, dict(plan=args.plan, phase=phase, key=list(key), **obj), LIMIT)
        _, rows = (
            read(args, phase, key, scans) if phase == PHASES[0] else repeated(args, key, scans)
        )
        return sum(v["result"]["steps"] for v in rows.values() if v is not None)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        total = 0
        for i, n in enumerate(pool.map(work, tasks), 1):
            total += n
            if i % 4 == 0:
                print(phase, i, "of", len(tasks), "groups", total, "steps", flush=True)


def collect(args, scans):
    if args.root.is_symlink() or {f.name for f in args.root.iterdir()} != set(PHASES):
        raise ValueError("Incomplete traversals")
    for phase in PHASES:
        expected = {path(args.root, phase, k).name for k in jobs(phase)}
        if expected != {p.name for p in (args.root / phase).iterdir()}:
            raise ValueError("Unexpected files in launch folder")
    rows = []
    paths = {}
    for k in jobs(PHASES[0]):
        scan, entries = repeated(args, k, scans)
        pin = hash_of(scan)
        paths[pin] = scan
        rows.append(dict(key=list(k), scan=pin, rows=entries))
    return dict(paths=paths, groups=rows)


def prior(inputs, exchange_pin):
    """Use all the original speed and rolling records. Require exact cold controls."""
    rule = op.cycles.s.validate(RULE, api.PIN)
    sources = rule["sources"]
    table, expected = {}, {}
    for source, names in (
        (service, api.CONTROLS),
        (trim, (api.PRIMARY,)),
        (exchange, (api.TRANSFER,)),
    ):
        pin = sources[str(source.OUT)] if source is not exchange else exchange_pin
        report = op.cycles.s.validate(source.OUT, pin)
        if (
            source.RAW.is_symlink()
            or report["archive"] != digest(source.RAW)
            or report["nominal_pN_nm"] != grid.MIDDLE
            or report["kernels"] != inputs.record["kernels"]
            or report["positions"] != inputs.record["positions"]
            or any(report["drawings"][k] != inputs.record["drawings"][k] for k in names)
        ):
            raise ValueError("Foreign parent run or changed geometry")
        records = store.read(source.RAW, store.LIMIT)
        if hash_of(records) != report["payload"]:
            raise ValueError("Unmatched payload")
        measured = grid.launches.matrix(report["drawings"], inputs.settings, records)
        for name in names:
            table[name] = measured[name]
        for row in records:
            step, j, name = row["key"]
            if name not in names:
                continue
            for r in row["records"]:
                if r["drive"] == "torque" and r["start"] in api.COLD:
                    expected[name, j, step, r["start"]] = r["result"]
    if set(expected) != set(jobs(PHASES[0])):
        raise ValueError("Incomplete cold controls")
    return table, expected


def evaluate(payload, inputs, scans, exchange_pin):
    original, expected = prior(inputs, exchange_pin)
    keys = jobs(PHASES[0])
    atlas = payload["paths"]
    if (
        set(payload) != {"paths", "groups"}
        or set(atlas) != {q["sha256"] for lst in scans.values() for q in lst}
        or any(hash_of(value) != key for key, value in atlas.items())
    ):
        raise ValueError("Mismatched or unused setup scan")
    methods = {n: {m: {p: {} for p in motion.PANELS} for m in api.METHODS} for n in api.NAMES}
    diagnostics = {n: {p: [] for p in motion.PANELS} for n in api.NAMES}
    precomputed = {h: solver.inspect(paths) for h, paths in atlas.items()}
    attempts, steps, resolved = 0, 0, 0
    for k, row in zip(keys, payload["groups"], strict=True):
        name, j, step, start = k
        h = row["scan"]
        records = row["rows"]
        mark = scans[name][j]
        if (
            set(row) != {"scan", "key", "rows"}
            or encode(row["key"]) != encode(k)
            or h != mark["sha256"]
            or any(mark[q] != atlas[h][q] for q in ("equilibria", "missing"))
        ):
            raise ValueError("Different position or angle")
        scores = solver.check_one(
            *request(inputs, k), step, start, inputs.settings, atlas[h], records, expected[k]
        )
        for m, v in scores.items():
            methods[name][m][step][j, "torque", start] = v
            attempts += 1
            if records[m] is not None:
                resolved += 1
                steps += records[m]["result"]["steps"]
        diagnostics[name][step].append((start, precomputed[h], records))
    if attempts != api.ATTEMPTS:
        raise ValueError("Missing attempts")
    return dict(
        attempts=attempts,
        repeated=attempts,
        resolved=resolved,
        steps=steps,
        grades={k: api.grade(original[k], v) for k, v in methods.items()},
        setup={
            k: {p: solver.explain(rows) for p, rows in value.items()}
            for k, value in diagnostics.items()
        },
        distinct_scans=len(atlas),
    )


def archive(args, inputs, scans):
    create = args.phase == "record"
    if any(p.is_symlink() or create and p.exists() for p in (OUT, RAW)):
        raise ValueError("Need fresh outputs")
    obj = store.read(RAW, store.LIMIT) if args.phase == "check" else collect(args, scans)
    report = evaluate(obj, inputs, scans, args.exchange)
    if create:
        f.budget(OUT.parent, args.output_reserve_gb, 28_000_000)
        store.save(RAW, obj, store.LIMIT)
    if args.phase != "check" and encode(obj) != encode(store.read(RAW, store.LIMIT)):
        raise ValueError("Different archived launches")
    result = dict(
        **inputs.record,
        plan=args.plan,
        exchange=args.exchange,
        archive=digest(RAW),
        payload=hash_of(obj),
        **report,
    )
    op.write_once(OUT, encode(result), not create)
    print(digest(OUT), report["attempts"], report["resolved"], report["steps"])
    for name, group in report["grades"].items():
        print(name, {m: (v["passing"], len(v["two_way"])) for m, v in group["methods"].items()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("plan", "validate", *PHASES, "record", "verify", "check"))
    cli.add_argument("--root", type=Path, default=Path("runs/start-angle"))
    cli.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    cli.add_argument("--plan")
    cli.add_argument("--exchange")
    args = cli.parse_args()
    setup = args.phase in ("plan", "validate")
    archive_mode = args.phase in ("record", "verify", "check")
    if not setup and not args.plan or archive_mode and not args.exchange:
        cli.error("Supply --plan after validation and --exchange for the final comparison")
    inputs = prepare(not archive_mode)
    if setup:
        if PLAN.is_symlink():
            raise ValueError("Unexpected plan destination")
        if args.phase == "plan":
            f.budget(PLAN.parent, args.output_reserve_gb, 2_000_000)
        obj = plan(inputs)
        op.write_once(PLAN, encode(obj), args.phase == "validate")
        print(
            digest(PLAN),
            len({x["sha256"] for seq in obj["scans"].values() for x in seq}),
            sum(bool(x["missing"]) for seq in obj["scans"].values() for x in seq),
        )
    else:
        scans = locked(inputs, args.plan)
        if archive_mode:
            archive(args, inputs, scans)
        else:
            run(args, inputs, scans)


if __name__ == "__main__":
    main()
