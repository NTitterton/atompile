"""Check and aggregate training labels without reading validation or test installations."""

import argparse
from pathlib import Path

from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import save
from nanollm.rival import game, label_report, package, targets


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=game.RUNS)
    cli.add_argument("--out", type=Path, default=targets.REPORT)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    result = label_report.result(args.root)
    if args.verify:
        compare_lock(package.read(args.out), result)
    else:
        save(args.out, result)
    print(args.out, result["split"]["validation"])


if __name__ == "__main__":
    main()
