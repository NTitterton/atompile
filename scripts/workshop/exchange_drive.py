"""Start four equal-mass gears after the first complete repair of cut 34."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from atompile import exchange_drive as api
from atompile.fetch import digest

if __package__:
    from . import trim_transfer as child
else:
    import trim_transfer as child

plan, static, encode, op = child.plan, child.static, child.encode, child.op
service, f, store = plan.service, plan.f, plan.service.store
group = service.group
motion, grid = api.motion, api.grid
PHASES = service.PHASES
NAME = "exchange-drive"
CONFIG = Path("configs/exchange-drive.json")
OUT = Path("reports/exchange-drive.json")
RAW = Path("reports/exchange-drive.json.gz")


def rules():
    cfg = op.cycles.s.validate(CONFIG, api.PIN)
    if any(Path(p).is_symlink() or digest(Path(p)) != v for p, v in cfg["sources"].items()):
        raise ValueError("Changed static records or solver")
    return cfg


def selection(cfg, controls):
    # Regrade all thirteen parent drawings and all seven nominated exchanges.
    source = cfg["sources"]
    fixed = plan.read(child.original.OUT)
    raw = op.archive(child.original.RAW, None, False)
    if encode(child.original.evaluate(controls.record, raw)) != encode(fixed):
        raise ValueError("Changed parent measurements")
    pick = source[str(child.t.PICKS)]
    inventory, votes = child.policy.locked(pick)
    offspring = child.geometry(controls, inventory, votes["choices"])
    saved = plan.read(child.OUT)
    info = offspring.record
    actual, decision = child.evaluate(
        info, op.archive(child.RAW, None, False), pick, fixed["results"]
    )
    if (
        saved["picks"] != pick
        or saved["parent_report"] != source[str(child.original.OUT)]
        or saved["raw"] != source[str(child.RAW)]
        or encode(saved["results"]) != encode(actual)
        or encode(saved["decision"]) != encode(decision)
        or encode(saved["drawings"]) != encode(info["drawings"])
        or sorted(k for k, q in info["drawings"].items() if q["parent"] == api.PARENT)
        != list(api.NAMES[1:])
    ):
        raise ValueError("Different proposals or forces")

    def choose(a, b):
        return {api.PARENT: a[api.PARENT], **{k: b[k] for k in api.NAMES[1:]}}

    drawings = choose(controls.record["drawings"], info["drawings"])
    grades = choose(fixed["results"], actual)
    api.validate(cfg, controls.settings, drawings, grades)
    return drawings, choose(controls.meshes, offspring.meshes)


def prepare(simulate):
    cfg = rules()
    controls = plan.locked(child.PLAN, simulate)
    drawings, meshes = selection(cfg, controls)
    record = dict(
        version=cfg["version"],
        rules=api.PIN,
        driver=digest(Path(__file__)),
        scoring=digest(Path(api.__file__)),
        kernels=controls.record["driver_kernels"],
        positions=controls.record["positions"],
        nominal_pN_nm=grid.MIDDLE,
        drawings=drawings,
    )
    return service.Inputs(controls.settings, meshes, record)


def assignments(phase):
    if phase not in PHASES:
        raise ValueError("Unexpected measurement pass")
    keys = [(p, j, k) for j, k, p in product(range(motion.POSITIONS), api.NAMES, motion.PANELS)]
    return keys if phase == PHASES[0] else keys[::-1]


def path(root, phase, key):
    step, j, name = key
    motion.indices(j)
    if (
        root.is_symlink()
        or phase not in PHASES
        or (root / phase).is_symlink()
        or step not in motion.PANELS
        or name not in api.NAMES
    ):
        raise ValueError("Invalid launch path")
    return root / phase / f"{step}.{j}.{name}.json.gz"


def read(root, phase, key, inputs):
    doc = store.read(path(root, phase, key), f.LIMIT)
    if encode(doc) != encode(
        dict(run=inputs.record, phase=phase, key=list(key), records=doc["records"])
    ):
        raise ValueError("Different measurement group")
    return group(key, inputs, doc["records"])


def run(args, inputs):
    root, phase = args.root, args.phase
    keys = assignments(phase)
    path(root, phase, keys[0]).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    f.budget(root, args.reserve_gb, 32_000_000)

    def integrate(key):
        before = read(root, PHASES[0], key, inputs) if phase == PHASES[1] else None
        dest = path(root, phase, key)
        if not dest.exists():
            f.budget(root, args.reserve_gb, 6_000_000)
            store.save(
                dest,
                dict(run=inputs.record, phase=phase, key=list(key), records=group(key, inputs)),
                f.LIMIT,
            )
        after = read(root, phase, key, inputs)
        if before is not None and encode(before) != encode(after):
            raise ValueError("Different repeated measurements")
        return sum(row["result"]["steps"] for row in after)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        steps = 0
        for i, n in enumerate(pool.map(integrate, keys), 1):
            steps += n
            if i % 4 == 0:
                print(phase, i, "of", len(keys), "groups", steps, "steps", flush=True)


def collect(root, inputs):
    if root.is_symlink() or set(p.name for p in root.iterdir()) != set(PHASES):
        raise ValueError("Need both measurement folders")
    for phase in PHASES:
        if {path(root, phase, k).name for k in assignments(phase)} != {
            p.name for p in (root / phase).iterdir()
        }:
            raise ValueError("Incomplete or extra measurements")
    rows = []
    for key in motion.cases(api.NAMES):
        a, b = (read(root, phase, key, inputs) for phase in PHASES)
        if encode(a) != encode(b):
            raise ValueError("Disagreed on repeated launch")
        rows.append(dict(key=list(key), records=a))
    return rows


def controls(inputs):
    old = plan.read(service.OUT)
    parent = inputs.record["drawings"][api.PARENT]
    if (
        old["positions"] != inputs.record["positions"]
        or old["kernels"] != inputs.record["kernels"]
        or old["nominal_pN_nm"] != grid.MIDDLE
        or old["archive"] != digest(service.RAW)
        or any(
            old["drawings"][k][item] != parent[item]
            for k in api.CONTROLS
            for item in ("driver", "envelope_A", "diameters_A")
        )
    ):
        raise ValueError("Different brake or exterior")
    prior = grid.launches.matrix(
        old["drawings"], inputs.settings, store.read(service.RAW, store.LIMIT)
    )
    data = grid.parents.summary(prior, old["static"])
    if any(encode(old[k]) != encode(v) for k, v in data.items()):
        raise ValueError("Changed reference grades")
    return {k: prior[k] for k in api.CONTROLS}


def evaluate(inputs, rows):
    data = grid.launches.matrix(inputs.record["drawings"], inputs.settings, rows)
    for k, r in zip(motion.cases(api.NAMES), rows, strict=True):
        group(k, inputs, r["records"])
    steps = sum(v["result"]["steps"] for row in rows for v in row["records"])
    n = sum(len(r["records"]) for r in rows)
    if n != 256 * len(api.NAMES):
        raise ValueError("Changed launch count")
    return dict(
        **inputs.record,
        recorded=n,
        repeated=n,
        steps=steps,
        payload=hashlib.sha256(encode(rows)).hexdigest(),
        results={k: api.previous.services(v) for k, v in data.items()},
        decision=api.compare(data, controls(inputs)),
    )


def archive(phase, root, reserve, inputs):
    create = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or create and p.exists() for p in (OUT, RAW)
    ):
        raise ValueError("Use fresh output paths")
    rows = store.read(RAW, store.LIMIT) if phase == "check" else collect(root, inputs)
    report = evaluate(inputs, rows)
    if create:
        f.budget(OUT.parent, reserve, 22_000_000)
        store.save(RAW, rows, store.LIMIT)
    if phase != "check" and encode(store.read(RAW, store.LIMIT)) != encode(rows):
        raise ValueError("Changed archive")
    op.write_once(OUT, encode(dict(**report, archive=digest(RAW))), not create)
    print(
        digest(OUT),
        report["recorded"],
        report["steps"],
        report["decision"]["qualifies"],
        flush=True,
    )
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("validate", *PHASES, "record", "verify", "check"))
    cli.add_argument("--root", type=Path, default=Path("runs") / NAME)
    cli.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    args = cli.parse_args()
    inputs = prepare(args.phase in ("validate", *PHASES))
    if args.phase in PHASES:
        run(args, inputs)
    elif args.phase == "validate":
        print(api.PIN, sorted(inputs.meshes), sorted(controls(inputs)))
    else:
        archive(args.phase, args.root, args.output_reserve_gb, inputs)


if __name__ == "__main__":
    main()
