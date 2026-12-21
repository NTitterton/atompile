"""Generate and audit teacher examples from fully verified frames."""

import argparse
from pathlib import Path

from atompile.curriculum import build

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*")
    p.add_argument("--data", type=Path, default=Path("artifacts/atompile"))
    p.add_argument("--work", type=Path, default=Path(".local/pile/built"))
    p.add_argument("--cache", type=Path, default=Path(".local/pile/tasks"))
    p.add_argument("--output", type=Path, default=Path("artifacts/atompile/tasks"))
    p.add_argument("--report", type=Path, default=Path("reports/curriculum.json"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--per-object", type=int)
    p.add_argument("--include", type=Path, nargs="+")
    p.add_argument("--stage-only", action="store_true")
    args = p.parse_args()
    if args.per_object is not None and args.per_object <= 0:
        p.error("Use a positive per-object cap")
    if not 1 <= args.workers <= 12:
        p.error("Use 1–12 workers")
    build(args)
