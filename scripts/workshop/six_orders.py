"""Record all six presentations before grading on the public AtomBench key."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile import six_orders as api
from atompile.fetch import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=("inputs", "validate", "predict", "record", "verify", "check", "grade", "regrade"),
    )
    p.add_argument("--root", type=Path, default=Path("artifacts/experiments"))
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--group", type=int, choices=range(len(api.GROUPS)))
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--plan")
    p.add_argument("--scores")
    args = p.parse_args()
    mode = args.action
    if mode in ("grade", "regrade", "check"):
        if not args.scores:
            p.error("Supply the practice prediction digest")
        if mode == "check":
            print(len(api.load(args.scores)[0]), "presentations")
            return
        result = api.grade(args.scores)
        blob = api.first.encode(result) + b"\n"
        if mode == "grade":
            with api.OUT.open("xb") as f:
                f.write(blob)
        if api.OUT.read_bytes() != blob:
            raise ValueError("Different practice results")
        print(digest(api.OUT), result["primary"])
        return
    from nanollm.workshop import six_orders as worker

    if args.checkpoints is None:
        args.checkpoints = worker.p.backbone.CHECKPOINTS
    if mode in ("inputs", "validate"):
        return worker.plan(args)
    if not args.output or args.plan != digest(api.PLAN):
        p.error("Supply the working directory and the registered prompt digest")
    plan = api.guide(api.config())
    if mode == "predict":
        if args.group is None:
            p.error("Choose a group")
        return worker.predict(args, plan)
    return worker.record(args, plan)


if __name__ == "__main__":
    main()
