"""Export and independently check the three-turn transmission study."""

import argparse
from pathlib import Path

from atompile import long_drive
from nanollm.gears import tournament

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=long_drive.ld.ROOT)
    p.add_argument("--dest", type=Path, default=long_drive.ROOT)
    p.add_argument("--report", type=Path, default=long_drive.REPORT)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--portable",
        action="store_true",
        help="Read results from a different native build and check against the original report",
    )
    a = p.parse_args()
    if a.portable and not a.verify:
        p.error("Portable verification requires --verify")
    if a.verify and not a.report.is_file():
        p.error("Expected the original report")
    if a.verify:
        report = long_drive.check(a.dest, portable=a.portable)["report"]
    else:
        report = long_drive.build(a.source, a.dest)
    tournament.save(a.report, report)
    print(report["rows"], report["steps"], report["primary"])
