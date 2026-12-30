"""Check which return repairs started in the patch shape of the released parent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import rim_patch as m
from atompile.fetch import digest

CFG = Path("configs/rim-patch.json")
PILOT = Path("reports/rim-patch-plan.json")
SCREEN = Path("reports/return-exchange-screen.json")
OUT = Path("reports/rim-patch.json")
encode = m.task.game.canonical


def inputs():
    if CFG.is_symlink() or digest(CFG) != m.RULES:
        raise ValueError("Different analysis")
    plan = json.loads(CFG.read_bytes())
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in plan["inputs"].items()):
        raise ValueError("Wrong parent reports or reader")
    return plan


def direct(cfg, root, planning):
    from nanollm.workshop import recovery_archive as g

    docs, pins, stock, _ = g.content(partial=planning)
    raw = g.baseline(docs)
    m.api.original(docs, pins, raw)
    name = m.task.PARENT
    (trial,) = (
        r for r in g.trials("untreated", raw, stock) if r["gear"] == name and r["level"] == "high"
    )

    def arrays(t):
        return g.arrays(root, g.g.table([t], g.g.TRIALS), stock)

    parent = {
        p.name: p for p in g.st.checked({**trial, "study": "service"}, stock[name], arrays(trial))
    }
    patch = m.reference(cfg, stock, docs["drawing"], parent)
    if planning:
        return patch.plan
    raw = g.raw_data("return-exchange-screen", docs["screen"])
    m.api.screen(docs, pins, raw)

    def stream():
        for t in g.trials("screen", raw, stock):
            key = t["gear"]
            yield key, m.api.screened(t, stock[key], arrays(t))

    return m.report(cfg, patch, docs, stream())


def locked(file, sha):
    if file.is_symlink() or not sha or digest(file) != sha:
        raise ValueError("Need the original site plan and complete first screen")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["plan", "record", "verify", "table"])
    cli.add_argument("--root", type=Path)
    cli.add_argument("--tables", type=Path, default=m.api.DIRECTORY)
    cli.add_argument("--manifest")
    cli.add_argument("--screen")
    cli.add_argument("--plan")
    cli.add_argument("--check", action="store_true", help="Compare the original planning run")
    args = cli.parse_args()
    planning = args.stage == "plan"
    cfg = inputs()
    if args.check and not planning:
        cli.error("Use verify or table to compare a complete score")
    if args.stage != "table" and (not args.root or args.manifest):
        cli.error("Set --root to the simulations directory")
    if not planning:
        locked(PILOT, args.plan)
        locked(SCREEN, args.screen)
    if args.stage == "table":
        if args.root:
            cli.error("Choose table replay without the simulation files")
        result = m.replay(cfg, m.api.evidence(args.tables, sha256=args.manifest))
    else:
        result = direct(cfg, args.root, planning)
    dest = PILOT if planning else OUT
    if not planning:
        if result.pop("plan") != json.loads(PILOT.read_bytes()):
            raise ValueError("Different sites from original comparison")
        result.update(screen=args.screen, plan=args.plan)
    if dest.is_symlink():
        raise ValueError("Unexpected output link")
    data = encode(result) + b"\n"
    if args.stage in ("verify", "table") or args.check:
        if dest.read_bytes() != data:
            raise ValueError("Different measured results")
    else:
        with dest.open("xb") as out:
            out.write(data)
    print(dest, digest(dest), len(data))
    print(result["scale_A"] if planning else result["primary"])


if __name__ == "__main__":
    main()
