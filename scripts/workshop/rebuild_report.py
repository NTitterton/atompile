"""Measure frozen Rebuild deployments from the signed-off two-attempt screen."""

import argparse
from pathlib import Path

from atompile import shim_game
from atompile.fetch import digest
from nanollm.rival import league
from nanollm.workshop import rebuild as r
from nanollm.workshop.rebuild_report import measure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", required=True, help="SHA-256 of the published final installation file")
    p.add_argument(
        "--shims", type=Path, default=shim_game.DIRECTORY, help="Original Shims training games"
    )
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    report, *_ = measure(r.ROOT, a.seal, original=a.shims)
    league.ensure(r.REPORT, report, verify=a.verify)
    print(r.REPORT, digest(r.REPORT), report["primary"])


if __name__ == "__main__":
    main()
