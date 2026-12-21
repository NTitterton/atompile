"""Measure all library actions under constant torque and a moving output support."""

import argparse

from nanollm.library import powered as study
from nanollm.synthesis import space

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roles", nargs="+", choices=(*study.TRAIN, *study.TEST))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--reserve-gb", type=int, default=750)
    args = p.parse_args()
    if (
        not 1 <= args.workers <= 18
        or args.reserve_gb < 1
        or args.limit is not None
        and args.limit < 1
    ):
        p.error("Request positive counts, disk reserve, and 1 to 18 workers")
    domain = space.Domain()
    archive = study.reference()
    for role in args.roles:
        panel = study.Panel.open(study.ROOT, role, archive, create=not args.verify)
        panel.run(
            0 if args.verify else args.workers, domain, reserve=args.reserve_gb, limit=args.limit
        )
