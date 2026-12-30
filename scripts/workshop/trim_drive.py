"""Test both mandatory probes and every lightest distinct static success against the brake."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from atompile import trim_service as score
from atompile.fetch import digest

if __package__:
    from . import trim_loads as bend
else:
    import trim_loads as bend

plan = bend.plan
service, static, encode, f = plan.service, plan.static, plan.encode, plan.f
motion, store, group = score.motion, service.store, service.group
Inputs = service.Inputs
PHASES = service.PHASES
NAME = "trim-drive"
PIN = bend.PLAN
OUT = Path("reports/trim-drive.json")
RAW = Path("reports/trim-drive.json.gz")


def qualify(info, pin):
    observed = bend.op.cycles.s.validate(bend.OUT, pin)
    if bend.RAW.is_symlink() or observed["raw"] != digest(bend.RAW):
        raise ValueError("Changed static archive")
    result = bend.evaluate(info, bend.op.archive(bend.RAW, None, False))
    if encode(result) != encode(observed):
        raise ValueError("Changed prior static trials")
    return result["decision"]["drive"]


def prepare(simulate, pin):
    inputs = plan.locked(PIN, simulate)
    names = qualify(inputs.record, pin)
    record = dict(
        version="trim-drive-1",
        plan=PIN,
        rules=plan.PIN,
        driver=digest(Path(__file__)),
        kernels=inputs.record["driver_kernels"],
        drawings={k: inputs.record["drawings"][k] for k in names},
        positions=inputs.record["positions"],
        nominal_pN_nm=score.MIDDLE,
        static=pin,
    )
    return Inputs(inputs.settings, {k: inputs.meshes[k] for k in names}, record)


def assignments(phase, names):
    if (
        phase not in PHASES
        or list(names) != sorted(set(names))
        or not set(score.FIXED) <= set(names) <= set(score.NAMES)
    ):
        raise ValueError("Unexpected drive roster")
    jobs = [(p, j, n) for j, n, p in product(range(motion.POSITIONS), names, motion.PANELS)]
    return jobs if phase == PHASES[0] else jobs[::-1]


def path(root, phase, key):
    step, j, name = key
    if (
        root.is_symlink()
        or phase not in PHASES
        or (root / phase).is_symlink()
        or step not in motion.PANELS
        or name not in score.NAMES
    ):
        raise ValueError("Invalid trim launch path")
    motion.indices(j)
    return root / phase / f"{step}.{j}.{name}.json.gz"


def load(root, phase, key, inputs):
    if key[2] not in inputs.meshes:
        raise ValueError("Unexpected drawing")
    doc = store.read(path(root, phase, key), f.LIMIT)
    if encode(doc) != encode(
        dict(run=inputs.record, phase=phase, key=list(key), records=doc["records"])
    ):
        raise ValueError("Different trim run")
    return group(key, inputs, doc["records"])


def run(args):
    root, phase = args.root, args.phase
    inputs = prepare(True, args.static)
    jobs = assignments(phase, sorted(inputs.meshes))
    path(root, phase, jobs[0]).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    f.budget(root, args.reserve_gb, 26_000_000)

    def work(key):
        out = path(root, phase, key)
        previous = load(root, PHASES[0], key, inputs) if phase == PHASES[1] else None
        if not out.exists():
            f.budget(root, args.reserve_gb, 6_000_000)
            store.save(
                out,
                dict(run=inputs.record, phase=phase, key=list(key), records=group(key, inputs)),
                f.LIMIT,
            )
        records = load(root, phase, key, inputs)
        if previous is not None and encode(previous) != encode(records):
            raise ValueError("Different repeated integrations")
        return sum(v["result"]["steps"] for v in records)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        steps = 0
        for i, n in enumerate(pool.map(work, jobs), 1):
            steps += n
            if i % 4 == 0 or i == len(jobs):
                print(phase, i, "of", len(jobs), "groups", steps, "steps", flush=True)


def collect(root, inputs):
    for phase in PHASES:
        files = {path(root, phase, k).name for k in motion.cases(sorted(inputs.meshes))}
        if {p.name for p in (root / phase).iterdir()} != files:
            raise ValueError("Incomplete or unlisted measurements")
    rows = []
    for k in motion.cases(sorted(inputs.meshes)):
        a, b = (load(root, s, k, inputs) for s in PHASES)
        if encode(a) != encode(b):
            raise ValueError("Different repeated integrations")
        rows.append(dict(key=list(k), records=a))
    return rows


def evaluate(inputs, rows):
    matrix = score.launches.matrix(inputs.record["drawings"], inputs.settings, rows)
    for k, row in zip(motion.cases(sorted(inputs.meshes)), rows, strict=True):
        group(k, inputs, row["records"])
    steps = sum(rec["result"]["steps"] for row in rows for rec in row["records"])
    total = sum(len(r["records"]) for r in rows)
    if total != 256 * len(inputs.meshes):
        raise ValueError("Incomplete trim motion archive")
    return dict(
        **inputs.record,
        recorded=total,
        repeated=total,
        steps=steps,
        payload=hashlib.sha256(encode(rows)).hexdigest(),
        results={
            k: {d: motion.describe(motion.service(row, d)) for d in score.SERVICES}
            for k, row in matrix.items()
        },
    )


def archive(phase, root, reserve, pin):
    record = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or record and p.exists() for p in (OUT, RAW)
    ):
        raise ValueError("Use new, separate trim outputs")
    inputs = prepare(False, pin)
    rows = store.read(RAW, store.LIMIT) if phase == "check" else collect(root, inputs)
    report = evaluate(inputs, rows)
    if record:
        f.budget(OUT.parent, reserve, 22_000_000)
        store.save(RAW, rows, store.LIMIT)
    if phase != "check" and encode(store.read(RAW, store.LIMIT)) != encode(rows):
        raise ValueError("Mismatched trim archive")
    static.op.write_once(OUT, encode(dict(**report, archive=digest(RAW))), not record)
    print(digest(OUT), report["recorded"], report["steps"], flush=True)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("validate", *PHASES, "record", "verify", "check"))
    cli.add_argument("--root", type=Path, default=Path("runs") / NAME)
    cli.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    cli.add_argument("--static", help="Trusted digest for the completed signed trials")
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    args = cli.parse_args()
    if args.phase == "check" and args.static is None:
        if OUT.is_symlink():
            cli.error("Use the published run")
        args.static = plan.read(OUT)["static"]
    if not args.static:
        cli.error("Pin the completed static measurements")
    if args.phase in PHASES:
        run(args)
    elif args.phase == "validate":
        doc = prepare(True, args.static).record
        print(doc["plan"], sorted(doc["drawings"]), doc["nominal_pN_nm"])
    else:
        archive(args.phase, args.root, args.output_reserve_gb, args.static)


if __name__ == "__main__":
    main()
