"""Check whether the chosen torque edits perform better than random reassignment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanollm.rival import league
from nanollm.workshop import motor_archive as archive
from nanollm.workshop import motor_reassignment as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=data.live.ROOT)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--contacts", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    book = data.live.locked(a.root, data.settings()["edits"])
    with ThreadPoolExecutor(a.workers) as pool:
        _, report = archive.assignments(
            a.root, book, pool=None if a.verify else pool, reserve=a.reserve_gb, contacts=a.contacts
        )
    league.ensure(data.REPORT, report, verify=a.verify)
    print(report["results"]["score"])
    print(report["results"]["rule"]["estimates"]["score"])


if __name__ == "__main__":
    main()
