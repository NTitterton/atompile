"""Repeat every launch with direct rigid contacts for the eight surviving edits."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from atompile import common_gains as study
from atompile.fetch import digest
from nanollm.workshop import motion_search as store
from nanollm.workshop import repair_checks as frozen
from nanollm.workshop import tooth_motion as solver

encode = store.encode
PLAN = Path("reports/common-gains-plan.json")
OUT = Path("reports/common-gains.json")
RAW = OUT.with_suffix(".json.gz")
STEPS = study.STEPS


def plan():
    cfg = study.settings()
    base = Path("reports")
    scores = store.load(base / "repair-sensitivity.json")
    source = store.load(base / "repair-sensitivity-plan.json")
    rows = store.raw(base / "repair-sensitivity.json.gz", 1_500_000)
    if (
        scores["plan"] != cfg["inputs"][str(base / "repair-sensitivity-plan.json")]
        or scores["raw"] != cfg["inputs"][str(base / "repair-sensitivity.json.gz")]
        or scores["recorded"] != scores["repeated"]
        or scores["recorded"] != 458752
    ):
        raise ValueError("Unverified sensitivity panel")
    drafts = store.load(base / "protected-drawings.json")["drafts"]
    selection = study.select(cfg, drafts, source, rows, scores)
    names = set(selection["names"])
    for historic in (
        "protected-direct",
        "neighbor-contacts",
        "launch-contact",
        "motion-trials",
        "three-repairs-direct",
        "tooth-motion",
    ):
        control = store.load(base / (historic + ".json"))
        if names.intersection(control["names"]) or names.intersection(control.get("drawings", {})):
            raise ValueError("Drawing already has a direct result")
    return dict(
        version=cfg["version"],
        protocol=study.PIN,
        source=cfg["inputs"]["reports/repair-sensitivity.json"],
        runner=digest(Path(__file__)),
        scorer=digest(Path(study.__file__)),
        **selection,
    )


def tasks(names, reverse):
    if type(reverse) is not bool or sorted(set(names)) != names or len(names) != 16:
        raise ValueError("Expected 16 drawings")
    order = [(step, j, w) for j, w, step in product(range(16), names, STEPS)]
    if len(order) != 512 or set(order) != set(solver.scoring.cases(names)):
        raise ValueError("Missing launch group")
    return order[::-1] if reverse else order


def identity(selected, sha, live):
    if not sha or PLAN.is_symlink() or digest(PLAN) != sha or PLAN.read_bytes() != encode(selected):
        raise ValueError("Supply the published selection SHA-256")
    _, info = solver.identity(live)
    names = selected["names"]
    if set(names).intersection(info["names"]):
        raise ValueError("Changed control panel")
    return {
        **info,
        "version": "common-gains-direct-1",
        "names": names,
        "selection": sha,
        "drawings": {w: solver.p.assembly(w)[1] for w in names},
    }


def launch(args, stamp):
    root, phase = args.root, args.phase
    reverse = frozen.require(root, phase, args.workers)
    if reverse:
        solver.inventory(root, solver.PHASES[0], stamp)
    elif (root / solver.PHASES[1]).exists():
        raise ValueError("First pass closed")
    frozen.directory(root, phase, args.reserve_gb)
    jobs = tasks(stamp["names"], reverse)

    def visit(k):
        return solver.visit(root, phase, k, stamp, args.reserve_gb)

    count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, n in enumerate(pool.map(visit, jobs), 1):
            count += n
            if i % 4 == 0:
                print(phase, i, "of", len(jobs), "groups", count, "steps", flush=True)
    solver.inventory(root, phase, stamp)


def score(args, selected, stamp):
    create = frozen.destination(OUT, args.phase)
    saved = args.phase == "check"
    if not saved and (
        args.root.is_symlink() or {p.name for p in args.root.iterdir()} != set(solver.PHASES)
    ):
        raise ValueError("Need exactly two direct traversals")
    rows = (
        solver.common.read(RAW, solver.common.LIMIT) if saved else solver.collect(args.root, stamp)
    )
    meta = solver.validate(stamp, rows)
    if meta["recorded"] != 4096 or meta["repeated"] != meta["recorded"]:
        raise ValueError("Incomplete contacts")
    results = study.contact.motion.matrix(stamp["drawings"], solver.f.settings(), rows)
    grades = study.evaluate(selected, results)
    if create:
        solver.f.budget(RAW.parent, args.output_reserve_gb, 40_000_000)
        solver.common.save(RAW, rows, solver.common.LIMIT)
    if encode(solver.common.read(RAW, solver.common.LIMIT)) != encode(rows):
        raise ValueError("Direct archive changed")
    frozen.save(OUT, dict(**meta, **grades), create)
    print("Recovered without loss", grades["recovered"], grades["any_common_win"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase", choices=("plan", "inspect", *solver.PHASES, "record", "verify", "check")
    )
    p.add_argument("--plan")
    p.add_argument("--workers", type=int, choices=range(1, 11), default=1)
    p.add_argument("--root", type=Path)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=8)
    args = p.parse_args()
    if args.phase not in ("plan", "inspect", "check") and args.root is None:
        p.error("Supply --root")
    if (args.phase == "plan") == bool(args.plan):
        p.error("Supply --plan after making a selection")
    selected = plan()
    if args.phase == "plan":
        store.src.write_once(PLAN, encode(selected), False)
        print(digest(PLAN), [x["index"] for x in selected["cases"]])
        return
    stamp = identity(selected, args.plan, args.phase in solver.PHASES or args.phase == "inspect")
    if args.phase == "inspect":
        print(len(stamp["drawings"]), len(tasks(stamp["names"], False)), study.PIN)
    elif args.phase in solver.PHASES:
        launch(args, stamp)
    else:
        score(args, selected, stamp)


if __name__ == "__main__":
    main()
