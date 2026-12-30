"""Push each crossed follower at 1,070 pN nm, restart from zero, then reverse the order."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from atompile import crossed_gears as score
from atompile.fetch import digest

if __package__:
    from . import crossed_gears as plan
else:
    import crossed_gears as plan

static, encode = plan.static, plan.encode
op, p, rig = static.op, static.p, static.rig
PLAN = "317b2dad4c3cc8813e2cf913ab4c07f9e2c6ace6f35105c3d546455fa08f1fa1"
LEVEL = "middle"
ROOT = Path("runs/crossed-loads")
OUT = Path("reports/crossed-loads.json")
RAW = Path("reports/crossed-loads.json.gz")


def fields(info, name):
    body, pattern = score.SCHEDULE[name]
    row = info["profiles"][name]
    if row["body"] != body or row["program"] != pattern:
        raise ValueError("Wrong torque profile")
    return info["fixtures"][pattern]["fields"]


def sweep(args, inputs):
    if digest(args.library) != p.original.LIBRARY:
        raise ValueError("Changed simulator")
    info = inputs.record
    gears = {k: v.follower for k, v in inputs.meshes.items()}
    known = info["profiles"]
    if set(gears) != set(known):
        raise ValueError("Different body list")
    reverse = args.mode == "repeat"
    root = args.root / args.level
    for folder in (args.root, root, root / ("second" if reverse else "first")):
        rig.accessible(folder, False, args.reserve_gb)
    if reverse and (
        (root / "first").is_symlink() or {x.name for x in (root / "first").iterdir()} != set(known)
    ):
        raise ValueError("Missing first pass")
    rig.f.budget(root, args.reserve_gb, 16000000 * len(known))
    rig.save(root / "plan.sha256", args.plan.encode())
    n = score.MIDDLE
    jobs = [
        (args, k, gears[k], n, known[k], fields(info, k), info["limits"])
        for k in op.ranges(sorted(known), reverse)
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        if set(pool.map(static.trial, jobs)) != set(known):
            raise ValueError("Incomplete torque panel")


def collect(root, info):
    if root.is_symlink() or {x.name for x in root.iterdir()} != {LEVEL}:
        raise ValueError("Expected only the middle level")
    top = root / LEVEL
    if top.is_symlink() or {x.name for x in top.iterdir()} != {"plan.sha256", "first", "second"}:
        raise ValueError("Missing one traversal")
    mark = top / "plan.sha256"
    if mark.is_symlink() or not mark.is_file():
        raise ValueError("Missing plan digest")
    op.write_once(mark, PLAN.encode(), True)
    rows = {}
    for part in (top / "first", top / "second"):
        if part.is_symlink() or {x.name for x in part.iterdir()} != set(score.NAMES):
            raise ValueError("Need all six drawings")
        for key in score.NAMES:
            count = info["profiles"][key]["follower_atoms"]
            row = static.read(part / key, PLAN, key, LEVEL, score.MIDDLE, count)
            if encode(row) != encode(rows.setdefault(key, row)):
                raise ValueError("Different repeat")
    return rows


def evaluate(info, rows):
    if set(rows) != set(score.NAMES):
        raise ValueError("Incomplete loads")
    results = {}
    for k in score.NAMES:
        row = rows[k]
        if row["plan"] != PLAN or row["name"] != k or row["level"] != LEVEL:
            raise ValueError("Different load assignment")
        profile = info["profiles"][k]
        grade = static.a.evaluate(row, score.MIDDLE, profile, fields(info, k), info["limits"])
        results[k] = dict(
            **grade,
            mass_mDa=profile["mass_mDa"],
            extrapolated=sum(bool(q["extrapolated"]) for q in profile["estimates"].values()),
        )
    return dict(
        version="crossed-loads-1",
        rules=plan.PIN,
        plan=PLAN,
        driver=digest(Path(__file__)),
        nominal_pN_nm=score.MIDDLE,
        raw=digest(RAW),
        results=results,
    )


def pack(mode, root, reserve):
    if mode not in ("record", "verify", "check"):
        raise ValueError("Unknown load operation")
    record = mode == "record"
    if any(x.is_symlink() or record and x.exists() for x in (OUT, RAW)):
        raise ValueError("Use fresh static outputs")
    if record:
        rig.f.budget(OUT.parent, reserve, op.LIMIT * 2)
    info = plan.locked(PLAN).record
    raw = collect(root, info) if mode != "check" else None
    rows = op.archive(RAW, raw, record)
    result = evaluate(info, rows)
    op.write_once(OUT, encode(result), not record)
    print(digest(OUT), sum(q["passed"] for q in result["results"].values()))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("measure", "repeat", "record", "verify", "check"))
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--library", type=Path, default=rig.stationary.SHARED)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    args = cli.parse_args()
    if args.mode in ("measure", "repeat"):
        args.plan = PLAN
        args.level = LEVEL
        sweep(args, plan.locked(PLAN))
        return
    pack(args.mode, args.root, args.output_reserve_gb)


if __name__ == "__main__":
    main()
