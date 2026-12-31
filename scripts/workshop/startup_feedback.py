"""Compare feedback during startup against three fixed signals and full torque."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import startup_feedback as api
from atompile.fetch import digest
from nanollm.workshop import startup_feedback as solver

if __package__:
    from . import torque_rise as old
else:
    import torque_rise as old

seats = old.seats
encode, store, op, f = seats.encode, seats.store, seats.op, seats.f
motion, hash_of, PHASES = seats.motion, seats.hash_of, seats.PHASES
RULE = Path("configs/startup-feedback.json")
OUT = Path("reports/startup-feedback.json")
RAW = Path("reports/startup-feedback.json.gz")
SIGNAL = Path("reports/startup-signal.json")
LIMIT = 225_000


def prepare(simulate):
    cfg = op.cycles.s.validate(RULE, api.PIN)
    api.validate(cfg)
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["sources"].items()):
        raise ValueError("Changed launch protocol or historical source")
    inputs, earlier, expected, prior = old.prepare(simulate)
    identity = dict(
        version=cfg["version"],
        protocol=api.PIN,
        prior=hash_of(prior),
        source=cfg["sources"][str(old.OUT)],
        runner=digest(Path(__file__)),
        scoring=digest(Path(api.__file__)),
        solver=digest(Path(solver.__file__)),
    )
    return inputs, earlier, expected, identity


def jobs(phase):
    return [key for key in seats.jobs(phase) if key[0] in api.NAMES]


def pilots():
    return tuple(
        (api.TRAIN[0], j, api.TRAIN[2], s)
        for j, s in ((0, api.COLD[1]), (0, api.COLD[0]), (2, api.COLD[0]))
    )


def control(inputs, expected, identity, again):
    """Only Cut 33. Freeze one time course and verify all three development starts."""
    records = {}
    first = api.TRAIN
    signal = None
    # The generating start comes first in both passes. The others can change order.
    keys = pilots()
    if again:
        keys = (keys[0], keys[2], keys[1])
    for key in keys:
        source = expected[key]
        rig, case = seats.request(inputs, key)
        pair, mount, req = f.rows.setup(rig, case, f.mode(key[2]))
        mesh, *_ = f.rows.duty.prepare(pair, mount, req)
        rows = {}
        for name in ("live", "step", "frozen"):
            trace, tape = solver.drive(mesh, source, name, signal)
            if key == first and name == "live":
                signal = list(map(float, tape[: api.SAMPLES]))
            row = solver.record(trace, tape, name, source)
            api.check(name, source, row, signal)
            rows[name] = row
            del trace
        records[key] = rows
    doc = dict(
        **identity,
        training=list(first),
        commands=signal,
        groups=[dict(key=list(k), rows=records[k]) for k in pilots()],
    )
    validate_signal(doc, expected, identity)
    op.write_once(SIGNAL, encode(doc), again)
    print("Cut 33", digest(SIGNAL), len(signal), "readings", flush=True)


def validate_signal(doc, expected, identity):
    if (
        set(doc) != set(identity) | {"training", "commands", "groups"}
        or any(doc[k] != v for k, v in identity.items())
        or doc["training"] != list(api.TRAIN)
    ):
        raise ValueError("Changed calibration source")
    signal = doc["commands"]
    api.fixed("frozen", signal)
    for key, group in zip(pilots(), doc["groups"], strict=True):
        rows = group["rows"]
        if (
            set(group) != {"key", "rows"}
            or group["key"] != list(key)
            or set(rows) != {"step", "live", "frozen"}
        ):
            raise ValueError("Development group changed")
        for m, row in rows.items():
            grade = api.check(m, expected[key], row, signal)
            if m == "step" and any(v != expected[key][k] for k, v in row["result"].items()):
                raise ValueError("Development baseline changed")
            if (
                key == api.TRAIN
                and m == "live"
                and (
                    not grade["ok"]
                    or [item[2] for item in row["travel"][:-1]] != signal
                    or encode(row) != encode(rows["frozen"])
                )
            ):
                raise ValueError("Changed development commands or their replay")
    return signal


def path(root, phase, key):
    if root.is_symlink() or (root / phase).is_symlink() or key not in jobs(phase):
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
    methods = {
        name: {m: {s: {} for s in motion.PANELS} for m in api.PROFILES} for name in api.NAMES
    }
    detail = {name: {s: [] for s in motion.PANELS} for name in api.NAMES}
    count = steps = 0
    for key, group in zip(jobs(PHASES[0]), records, strict=True):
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
            methods[name][m][s][j, "torque", d] = api.check(m, base, row, signal)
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
        f.budget(OUT.parent, args.output_reserve_gb, 35_000_000)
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
    p.add_argument("phase", choices=("control", "confirm", *PHASES, "record", "verify", "check"))
    p.add_argument("--signal", help="SHA-256 of the Cut 33 signal")
    p.add_argument("--root", type=Path, default=Path("runs/startup-feedback"))
    p.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    args = p.parse_args()
    pilot = args.phase in ("control", "confirm")
    inputs, earlier, expected, identity = prepare(pilot or args.phase in PHASES)
    if pilot:
        control(inputs, expected, identity, args.phase == "confirm")
        return
    if not args.signal:
        p.error("Specify --signal")
    doc = op.cycles.s.validate(SIGNAL, args.signal)
    signal = validate_signal(doc, expected, identity)
    identity["signal"] = args.signal
    print("Protocol", hash_of(identity), flush=True)
    if args.phase in PHASES:
        run(args, inputs, expected, hash_of(identity), signal)
    else:
        archive(args, earlier, expected, identity, signal)


if __name__ == "__main__":
    main()
