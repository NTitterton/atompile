"""Run all indexed starts on the six crossed drawings under the 1,070 pN nm brake."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from atompile import crossed_gears as score
from atompile.fetch import digest

if __package__:
    from . import crossed_gears as plan
else:
    import crossed_gears as plan

service, static, encode, f = plan.service, plan.static, plan.encode, plan.f
motion, store, group = score.motion, service.store, service.group
Inputs = service.Inputs
PHASES = service.PHASES
NAME = "crossed-motion"
GROUPS = len(score.NAMES) * motion.POSITIONS * len(motion.PANELS)
PIN = "317b2dad4c3cc8813e2cf913ab4c07f9e2c6ace6f35105c3d546455fa08f1fa1"
OUT = Path("reports/crossed-motion.json")
RAW = Path("reports/crossed-motion.json.gz")


def prepare(simulate):
    inputs = plan.locked(PIN, simulate)
    record = dict(
        version="crossed-motion-1",
        plan=PIN,
        rules=plan.PIN,
        driver=digest(Path(__file__)),
        kernels=inputs.record["driver_kernels"],
        drawings=inputs.record["drawings"],
        positions=inputs.record["positions"],
        nominal_pN_nm=score.MIDDLE,
    )
    return Inputs(inputs.settings, inputs.meshes, record)


def assignments(phase, start, end):
    if (
        phase not in PHASES
        or type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= GROUPS
    ):
        raise ValueError("Invalid measurement block")
    # Interleave timesteps to keep work balanced. Archive order is panel first.
    jobs = [(p, j, n) for j, n, p in product(range(motion.POSITIONS), score.NAMES, motion.PANELS)]
    part = jobs[start:end]
    return part if phase == PHASES[0] else part[::-1]


def path(root, phase, key):
    step, j, name = key
    if (
        root.is_symlink()
        or phase not in PHASES
        or (root / phase).is_symlink()
        or step not in motion.PANELS
        or name not in score.NAMES
    ):
        raise ValueError("Invalid crossed launch path")
    motion.indices(j)
    return root / phase / f"{step}.{j}.{name}.json.gz"


def load(root, phase, key, inputs):
    doc = store.read(path(root, phase, key), f.LIMIT)
    if encode(doc) != encode(
        dict(run=inputs.record, phase=phase, key=list(key), records=doc["records"])
    ):
        raise ValueError("Different crossed run")
    return group(key, inputs, doc["records"])


def run(args):
    root, phase = args.root, args.phase
    jobs = assignments(phase, args.start, args.end)
    path(root, phase, jobs[0]).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    f.budget(root, args.reserve_gb, 26_000_000)
    inputs = prepare(True)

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
        files = {path(root, phase, k).name for k in motion.cases(score.NAMES)}
        if {p.name for p in (root / phase).iterdir()} != files:
            raise ValueError("Incomplete or unlisted measurements")
    rows = []
    for k in motion.cases(score.NAMES):
        a, b = (load(root, s, k, inputs) for s in PHASES)
        if encode(a) != encode(b):
            raise ValueError("Different repeated integrations")
        rows.append(dict(key=list(k), records=a))
    return rows


def evaluate(inputs, rows):
    matrix = score.launches.matrix(inputs.record["drawings"], inputs.settings, rows)
    for k, row in zip(motion.cases(score.NAMES), rows, strict=True):
        group(k, inputs, row["records"])
    steps = sum(rec["result"]["steps"] for row in rows for rec in row["records"])
    total = sum(len(r["records"]) for r in rows)
    if total != 1536:
        raise ValueError("Incomplete crossed motion archive")
    return dict(
        **inputs.record,
        recorded=total,
        repeated=total,
        steps=steps,
        payload=hashlib.sha256(encode(rows)).hexdigest(),
        **score.summary(matrix),
    )


def archive(phase, root, reserve):
    record = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or record and p.exists() for p in (OUT, RAW)
    ):
        raise ValueError("Use new, separate crossed outputs")
    inputs = prepare(False)
    rows = store.read(RAW, store.LIMIT) if phase == "check" else collect(root, inputs)
    report = evaluate(inputs, rows)
    if record:
        f.budget(OUT.parent, reserve, 22_000_000)
        store.save(RAW, rows, store.LIMIT)
    if phase != "check" and encode(store.read(RAW, store.LIMIT)) != encode(rows):
        raise ValueError("Mismatched crossed archive")
    static.op.write_once(OUT, encode(dict(**report, archive=digest(RAW))), not record)
    print(digest(OUT), report["recorded"], report["steps"], flush=True)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("validate", *PHASES, "record", "verify", "check"))
    cli.add_argument("--root", type=Path, default=Path("runs") / NAME)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--end", type=int, default=GROUPS)
    cli.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    args = cli.parse_args()
    if args.phase in PHASES:
        run(args)
        return
    if (args.start, args.end) != (0, GROUPS):
        cli.error("Use the full set outside measurement")
    if args.phase == "validate":
        record = prepare(True).record
        print(len(record["drawings"]), record["plan"], record["nominal_pN_nm"])
    else:
        archive(args.phase, args.root, args.output_reserve_gb)


if __name__ == "__main__":
    main()
