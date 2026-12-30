"""Schedule rigid motion for three balanced H16s before opening their elastic scores."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from atompile import compact_drive as task
from atompile.fetch import digest

from . import balanced_rim as b
from . import small_rim_drive as drive

s, c, f = drive.s, drive.c, drive.f
NOMINATIONS = "58e862173f8ec8a21dd14f16f4941dd57858d3319cc01a121dbaac651e961d0c"
PLAN = Path("reports/compact-drive-plan.json")
MOTION = Path("reports/compact-drive-motion.json")
RAW = Path("reports/compact-drive.json.gz")
RESULT = Path("reports/compact-drive.json")
LIMIT = 8_000_000
FILES = (PLAN, MOTION, RESULT)


def setup(*, simulate=False):
    cfg = b.settings()
    layout, parts = b.restore(NOMINATIONS)
    chosen = task.choose(layout, cfg)
    if (chosen["eligible"], chosen["novel"]) != (36, 17):
        raise ValueError("Changed compact selection")
    stock = b.stock()
    spans = s.spans(cfg["follower"])
    rigs, drawings = {}, {}
    for name, uid in chosen["selected"].items():
        part = parts[uid]
        item = layout["finalists"][uid]
        if (
            s.outside(part, 32) != s.outside(stock.shape.part, 32)
            or min(spans.values()) - stock.driver.radius - 32 <= 10.2
            or part.radius != stock.shape.part.radius
        ):
            raise ValueError("Contact geometry changed")
        pair = f.parts.Mesh(stock.driver, part)
        mounts = {}
        for mount, span in spans.items():
            rig = rigs[name, mount] = s.Rig(name, pair, span)
            props = f.describe(rig)
            if (
                props["follower"] != item["follower"]
                or props["driver"] != layout["driver"]
                or props["mass_mDa"] != item["mass_mDa"]
                or props["follower_atoms"] != item["atoms"]
                or round(props["diameters_A"][1], 8) != cfg["diameter_A"]
            ):
                raise ValueError("Rebuilt geometry differs from nomination")
            mounts[mount] = dict(span_A=span, envelope_A=props["envelope_A"])
        drawings[name] = dict(**item, carbon_sha256=uid, moment_Da_A2=part.inertia, mounts=mounts)

    kernels = s.read(f.REUSED)["kernels"]
    if simulate and f.seal(s.settings()["inputs"][str(f.DRAWINGS)])["kernels"] != kernels:
        raise ValueError("Different motor kernels")
    report = dict(
        version="compact-drive-plan-1",
        nominations=NOMINATIONS,
        rules=b.PIN,
        service=f.PIN,
        geometry=s.PIN,
        source={
            m.__name__: digest(Path(m.__file__))
            for m in (b, b.results, drive, task, task.rim, task.power)
        },
        schedule=digest(Path(__file__)),
        kernels=kernels,
        driver=layout["driver"],
        selection=chosen,
        load_pN_nm=s.settings()["load_pN_nm"],
        drawings=drawings,
        groups=len(list(groups())),
    )
    if report["groups"] != 96 or report["load_pN_nm"] != 925:
        raise ValueError("Unexpected compact schedule")
    return report, rigs


def groups():
    cfg = f.settings()
    yield from product(cfg["panels"], task.NAMES, task.MOUNTS, cfg["tooth_indices"])


def label(key):
    if type(key) is not tuple or len(key) != 4 or type(key[-1]) is not int or key not in groups():
        raise ValueError("Unknown compact motion group")
    return ".".join(map(str, key)) + ".json.gz"


def launch(key, rigs, saved=None):
    label(key)
    panel, name, mount, tooth = key
    rig = rigs[name, mount]
    mode = f.mode(panel)
    cfg = f.settings()
    i = cfg["loads_pN_nm"].index(s.settings()["load_pN_nm"])
    if saved is not None and len(saved) != 8:
        raise ValueError("Expected eight starts")
    out = []
    for motor, start, case in f.cases(i, tooth):
        result = (
            s.rows.launch(rig, case, mode, motor) if saved is None else saved[len(out)]["result"]
        )
        s.rows.check(rig, case, mode, motor, result)
        task.power.measure(
            dict(key=[panel, name, i, tooth, motor, start], result=result),
            cfg,
            rig.machine.follower.inertia,
        )
        out.append(dict(drive=motor, start=start, result=result))
    if saved is not None and c.encode(out) != c.encode(saved):
        raise ValueError("Different compact start labels")
    return out


def stored(root, phase, key, pin, rigs):
    if phase not in drive.STAGES or root.is_symlink() or (root / phase).is_symlink():
        raise ValueError("Unexpected results folder or pass")
    value = drive.read(root / phase / label(key), f.LIMIT)
    if c.encode(value) != c.encode(
        dict(plan=pin, phase=phase, key=list(key), records=value["records"])
    ):
        raise ValueError("Changed launch identity")
    return launch(key, rigs, value["records"])


def run(args, rigs):
    root = args.root
    phase = args.action
    if phase not in drive.STAGES or args.mount not in task.MOUNTS:
        raise ValueError("Choose a pass and a mounting")
    dest = root / phase
    if root.is_symlink() or dest.is_symlink():
        raise ValueError("Use private nonlinked folders")
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [k for k in groups() if k[2] == args.mount]
    repeat = phase == "repeat"
    if repeat:
        jobs.reverse()
        for key in jobs:
            stored(root, "measure", key, args.plan, rigs)
    f.budget(root, args.reserve_gb, len(jobs) * f.LIMIT)

    def visit(key):
        path = dest / label(key)
        if not path.exists():
            rec = launch(key, rigs)
            f.budget(root, args.reserve_gb, 2 * f.LIMIT)
            drive.save(path, dict(plan=args.plan, phase=phase, key=list(key), records=rec), f.LIMIT)
        rec = stored(root, phase, key, args.plan, rigs)
        if repeat and c.encode(rec) != c.encode(stored(root, "measure", key, args.plan, rigs)):
            raise ValueError("Repeated motion changed")
        return sum(v["result"]["steps"] for v in rec)

    total = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, n in enumerate(pool.map(visit, jobs), 1):
            total += n
            print(phase, args.mount, i, "of", len(jobs), total, "steps", flush=True)


def collect(root, pin, rigs):
    if root.is_symlink() or {p.name for p in root.iterdir()} != set(drive.STAGES):
        raise ValueError("Unexpected compact archive")
    for phase in drive.STAGES:
        path = root / phase
        if path.is_symlink() or {p.name for p in path.iterdir()} != {label(k) for k in groups()}:
            raise ValueError("Incomplete compact pass")
    rows = []
    for key in groups():
        a, n = (stored(root, t, key, pin, rigs) for t in drive.STAGES)
        if c.encode(a) != c.encode(n):
            raise ValueError("Different compact measurements")
        rows.append(dict(key=list(key), records=a))
    return rows


def confirm(plan, pin, rigs, rows):
    n = 0
    for key, row in zip(groups(), rows, strict=True):
        if set(row) != {"key", "records"} or c.encode(row["key"]) != c.encode(list(key)):
            raise ValueError("Different group order")
        for x in launch(key, rigs, row["records"]):
            n += x["result"]["steps"]
    return dict(
        version="compact-drive-motion-1",
        plan=pin,
        launches=len(rows) * 8,
        repeated=len(rows) * 8,
        payload=hashlib.sha256(c.encode(rows)).hexdigest(),
        steps=n,
        summary=task.measurements(plan, f.settings(), rows),
    )


def grade(plan, pin, motion, audit, balance):
    if (
        motion["plan"] != pin
        or balance["plan"] != NOMINATIONS
        or balance["version"] != "balanced-rim-result-1"
        or balance["rules"] != b.PIN
    ):
        raise ValueError("Unmatched compliance and motion records")
    return dict(
        version="compact-drive-1",
        plan=pin,
        motion=audit,
        balance=digest(b.RESULT),
        **task.joined(plan, balance["drawings"], motion["summary"]),
    )


def check(path, value, record=False):
    if path.is_symlink() or path not in FILES:
        raise ValueError("Unexpected report path")
    if record:
        with path.open("x") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
    if c.encode(value) != c.encode(s.read(path)):
        raise ValueError("Report differs")
    print(path, digest(path), flush=True)


def main(args):
    op = args.action
    if op not in ("plan", *drive.STAGES, "pack", "verify", "check", "grade"):
        raise ValueError("Unknown compact task")
    run_now = op in drive.STAGES
    if (run_now or op in ("pack", "verify")) and args.root is None:
        raise ValueError("Specify a private working folder")
    if args.record and op not in ("plan", "grade"):
        raise ValueError("Use record only for plans or joint scores")
    if args.record or op == "pack":
        f.budget(PLAN.parent, args.output_reserve_gb, LIMIT + 2_000_000)
    plan, rigs = setup(simulate=run_now)
    if op == "plan":
        return check(PLAN, plan, args.record)
    if not args.plan or c.encode(plan) != c.encode(b.checked(PLAN, args.plan)):
        raise ValueError("Wrong motion plan")
    if run_now:
        return run(args, rigs)
    if op in ("pack", "verify"):
        rows = collect(args.root, args.plan, rigs)
    else:
        rows = drive.read(RAW, LIMIT)
    report = confirm(plan, args.plan, rigs, rows)
    if op == "pack":
        if MOTION.exists() or MOTION.is_symlink() or RAW.exists() or RAW.is_symlink():
            raise ValueError("Use fresh outputs")
        drive.save(RAW, rows, LIMIT)
    check(MOTION, report, op == "pack")
    if c.encode(rows) != c.encode(drive.read(RAW, LIMIT)):
        raise ValueError("Archived rows differ")
    if op == "grade":
        if args.motion != digest(MOTION) or not args.balance:
            raise ValueError("Supply both signed results")
        result = grade(plan, args.plan, report, args.motion, b.checked(b.RESULT, args.balance))
        check(RESULT, result, args.record)
