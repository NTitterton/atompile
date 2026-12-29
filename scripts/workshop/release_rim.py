"""Remove the applied force from every resolved endpoint of both free-rim studies."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from atompile import rim_recovery as returns
from atompile.fetch import digest

if __package__:
    from . import check_flex as audit
    from . import sector_restarts as other
else:
    import check_flex as audit
    import sector_restarts as other

lab, p, encode = audit.lab, audit.probe, audit.encode
SPEC = Path("configs/rim-recovery.json")
PIN = "c5608c76f0d9e9eb5e9f6a81e1260d74a0dd385db3a40ab4cd6b58543ac8453c"
PLAN = Path("reports/rim-release-plan.json")
ROOT = Path("runs/rim-release")
CHECKED = Path("reports/rim-release-audit.json")
RESULT = Path("reports/rim-recovery.json")


def fixed():
    if digest(SPEC) != PIN:
        raise ValueError("Changed unloading experiment")
    cfg = json.loads(audit.regular(SPEC))
    for name, sha in cfg["sources"].items():
        if Path(name).is_symlink() or digest(Path(name)) != sha:
            raise ValueError("Changed initial states")
    if tuple(cfg["thresholds_A"]) != returns.THRESHOLDS or cfg["energy_limit_eV"] != returns.ENERGY:
        raise ValueError("Changed criteria")
    return cfg


def lookup(mode):
    if mode not in returns.PATHS:
        raise ValueError("Unknown start")
    source = lab if mode == "direct" else other
    return json.loads(audit.regular(source.AUDIT)), json.loads(audit.regular(source.RESULTS))


def assignments():
    fixed()
    limits, frozen, header = other.conditions()
    jobs = []
    roster = {}
    for mode in returns.PATHS:
        inp, res = lookup(mode)
        selected = list(lab.jobs(frozen)) if mode == "direct" else other.tasks(frozen)
        if (
            inp["inputs"] != (header["original"] if mode == "direct" else header)
            or len(inp["states"]) != returns.COUNTS[mode]
            or {k[0] for k in selected} != set(inp["states"])
            or set(inp["states"]) != set(res["responses"])
        ):
            raise ValueError("Unexpected loading record")
        for uid, menu, q, arm in selected:
            record = inp["states"][uid]["record"]
            if (
                q["shapes"][arm] != record["carbon_sha256"]
                or uid != record["id"] + "." + record["arm"]
            ):
                raise ValueError("Wrong starting drawing")
            tags = returns.access(record, mode)
            key = mode + "." + uid
            if tags is None:
                roster[key] = dict(failure=record["failure"])
                continue
            if any(r["status"] != "resolved" for r in res["responses"][uid].values()):
                raise ValueError("Unresolved start")
            zero, rows = tags
            order = [f"{j}.{w}" for j in q["arcs"] for w in lab.score.LOADS[1:]]
            if set(rows) != set(order):
                raise ValueError("Different source steps")
            jobs.append((mode, uid, menu, arm, zero, {k: rows[k] for k in order}))
            roster[key] = dict(
                carbon=record["carbon_sha256"],
                zero=zero["state_sha256"],
                states={k: rows[k]["state_sha256"] for k in order},
            )
    if (
        len(jobs) != 52
        or len(roster) != 54
        or len({v for item in roster.values() for v in item.get("states", {}).values()}) != 416
    ):
        raise ValueError("Different trial count")
    out = dict(
        version="rim-release-inputs-1",
        specification=PIN,
        solver=p.evidence(),
        source=digest(Path(__file__)),
        analysis=digest(Path(returns.__file__)),
        records=roster,
    )
    return out, jobs, limits["limits"]


def key(job):
    return job[0] + "." + job[1]


def setup(job, args):
    mode, uid, menu, arm, zero, rows = job
    base = args.initial if mode == "direct" else args.restarted
    source = base / uid
    target = args.root / key(job)
    if base.is_symlink() or source.is_symlink() or target.is_symlink() or not source.is_dir():
        raise ValueError("Unexpected state folder")
    rotor = lab.panel.rotor(menu, arm)
    anchor = p.positions(source, "zero.bin", zero, len(rotor.atoms.numbers))
    return source, target, rotor, anchor


def solve(frame, sim, library, metric, y, path):
    try:
        _, record = p.original.reading(sim, library, frame, metric, y, 0, path)
    except ValueError as exc:
        if str(exc) not in lab.FAILURES or path.is_symlink() or path.exists():
            raise
        return dict(failure=str(exc), record=None)
    return dict(failure=None, record=record)


def simulate(task):
    job, args = task
    source, target, rotor, _ = setup(job, args)
    if args.verify and not target.is_dir():
        raise ValueError("Missing first pass")
    target.mkdir(exist_ok=True, mode=0o700)
    sim = p.rig.Simulator.local()
    rows = job[-1]
    frames = {int(k.split(".")[0]) for k in rows}
    fixtures = {j: p.model.Fixture.build(rotor, j) for j in frames}
    metric = p.scale.metric(fixtures[min(frames)])
    data = {}
    for name, reading in rows.items():
        j = int(name.split(".")[0])
        frame = fixtures[j]
        raw = p.positions(source, name + ".bin", reading, len(frame.z))
        y = raw[frame.order, :3]
        path = target / (name + ".bin")
        if args.verify and not path.is_file() and not (target / "receipt.json").is_file():
            raise ValueError("Missing measurement")
        if args.verify:
            item = json.loads(audit.regular(target / "receipt.json"))[name]
            if (item["failure"] is None) != path.is_file():
                raise ValueError("Unexpected state inventory")
        data[name] = solve(frame, sim, args.library, metric, y, path)
    p.rig.save(target / "receipt.json", encode(data))
    if {x.name for x in target.iterdir()} != {
        "receipt.json",
        *(k + ".bin" for k, t in data.items() if t["failure"] is None),
    }:
        raise ValueError("Unexpected endpoint")
    return key(job), digest(target / "receipt.json")


def seal(root, name, data, require):
    path = root / name
    if require and not path.is_file():
        raise ValueError("Missing record")
    p.rig.save(path, encode(data))


def checked(root, plan, jobs):
    endpoints = {key(job) for job in jobs}
    if (
        root.is_symlink()
        or not root.is_dir()
        or {f.name for f in root.iterdir()}
        != endpoints | {"INPUTS.json", "PASS.json", "REPEATED.json"}
    ):
        raise ValueError("Unexpected repeat folder")
    records = {uid: digest(root / uid / "receipt.json") for uid in endpoints}
    seal(root, "INPUTS.json", plan, True)
    seal(root, "PASS.json", records, True)
    seal(root, "REPEATED.json", records, True)
    return lab.label(records)


def options(p):
    p.add_argument("--initial", type=Path, default=lab.FOLDER)
    p.add_argument("--restarted", type=Path, default=other.FOLDER)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--library", type=Path)
    p.add_argument("--plan", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")


def roster(args):
    if args.plan == "prepare":
        raise ValueError("Need an existing plan")
    plan, jobs, limits = assignments()
    if (
        not args.library
        or digest(args.library) != p.original.LIBRARY
        or PLAN.is_symlink()
        or digest(PLAN) != args.plan
        or json.loads(audit.regular(PLAN)) != plan
    ):
        raise ValueError("Wrong force build or plan")
    return plan, jobs, limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    if args.plan == "prepare":
        plan, _, _ = assignments()
        audit.output(PLAN, args.record, plan)
        return
    plan, jobs, _ = roster(args)
    r = args.root
    if (
        not 1 <= args.workers <= 8
        or r.is_symlink()
        or (args.verify and not r.is_dir())
        or any(r.resolve() == d.resolve() for d in [args.initial, args.restarted])
    ):
        raise ValueError("Expected bounded workers and independent state storage")
    r.mkdir(exist_ok=True, mode=0o700, parents=True)
    if (
        not math.isfinite(args.reserve_gb)
        or args.reserve_gb < 1
        or shutil.disk_usage(r).free < args.reserve_gb * 1e9 + 300_000_000
    ):
        raise ValueError("Insufficient space for returned states")
    if args.record and (r / "REPEATED.json").exists():
        raise ValueError("Already repeated")
    seal(r, "INPUTS.json", plan, args.verify)
    records = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for name, sha in pool.map(simulate, [(job, args) for job in jobs]):
            records[name] = sha
            print(
                "repeated" if args.verify else "released", len(records), "of", len(jobs), flush=True
            )
    seal(r, "PASS.json", records, args.verify)
    if args.verify:
        seal(r, "REPEATED.json", records, False)
        print(checked(r, plan, jobs))


if __name__ == "__main__":
    main()
