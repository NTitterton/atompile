"""Freeze rankings, grade a budgeted repair and test the same witnesses on shorter steps."""

import argparse
import gzip

from atompile import repair_budget as game
from atompile.fetch import digest
from nanollm.workshop import inspection_trials as trials

r = game.rules
save = trials.search.src.write_once
encode = game.c.write


def run(args):
    verify = args.verify
    if args.phase == "orders":
        result = r.rankings(verify).stamp()
        output = r.PLAN
    elif args.phase == "grade":
        output = game.OUT
        result, log = game.calculate(args.orders, verify)
        raw = encode(log)
        if len(raw) > game.LIMIT:
            raise ValueError("Unexpected transcript size")
        if not verify:
            trials.search.m.f.budget(output.parent, args.reserve_gb, game.LIMIT * 2)
            save(game.RAW, gzip.compress(raw, compresslevel=6, mtime=0), False)
        if game.RAW.is_symlink() or game.RAW.stat().st_size > game.LIMIT:
            raise ValueError("Missing transcript")
        with gzip.open(game.RAW, "rb") as inp:
            if inp.read(game.LIMIT + 1) != raw:
                raise ValueError("Different queries")
        result["archive"] = digest(game.RAW)
    elif args.phase == "recount":
        _, records = game.recount(args.orders, args.grade)
        print({k: int((x[:, 1] >= 0).sum()) for k, x in records.items()}, flush=True)
        return
    elif args.phase == "finer":
        output = game.STEPS
        result = game.refine(args.orders, args.grade, args.refinement)
    else:
        raise ValueError("Unknown phase")
    if not verify:
        trials.search.m.f.budget(output.parent, args.reserve_gb, game.LIMIT)
    save(output, encode(result), verify)
    print(
        args.phase,
        digest(output),
        result.get("placement", result.get("primary", "done")),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("orders", "grade", "recount", "finer"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--orders")
    p.add_argument("--grade")
    p.add_argument("--refinement")
    a = p.parse_args()
    if a.phase != "orders" and not a.orders:
        p.error("Supply the published ranking digest")
    if a.phase in ("recount", "finer") and not a.grade:
        p.error("Supply the score digest")
    if a.phase == "finer" and not a.refinement:
        p.error("Supply the published fine-grid digest")
    run(a)


if __name__ == "__main__":
    main()
