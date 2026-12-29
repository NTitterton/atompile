"""Freeze the two pattern choices and all starting seats before either load test."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import mesh_trials as t


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=t.PLAN)
    parser.add_argument("--scan", required=True, help="SHA-256 of the repeated complete rigid scan")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    doc = t.plan(args.scan)
    if args.record and (args.plan.exists() or args.plan.is_symlink()):
        parser.error("Use a new plan")
    t.scan.write_once(args.plan, t.encode(doc), args.verify)
    print(len(doc["cases"]), t.digest(args.plan))


if __name__ == "__main__":
    main()
