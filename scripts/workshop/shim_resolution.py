"""Check a separate subset of training sites at the held-out panel timestep."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

from atompile.fetch import digest
from nanollm.rival import league
from nanollm.workshop import shim_resolution as check
from nanollm.workshop import shims


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 13))
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    with nullcontext(None) if a.verify else ThreadPoolExecutor(a.workers) as pool:
        report, _ = check.run(shims.ROOT, pool=pool, reserve=a.reserve_gb)
    league.ensure(check.REPORT, report, verify=a.verify)
    print(check.REPORT, digest(check.REPORT), report["primary"])


if __name__ == "__main__":
    main()
