"""Freeze two starting drawings, complete opening menus and original numerical rule."""

import argparse
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import regrow as r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=r.ROOT)
    flag = parser.add_mutually_exclusive_group(required=True)
    flag.add_argument("--record", action="store_true")
    flag.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.report.is_symlink() or args.report.exists() == args.record:
        parser.error("Use a new report, or verify a frozen one")
    data = r.opening()
    if args.record:
        with args.report.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    elif r.c.encode(data) != r.c.encode(r.read(args.report)):
        raise ValueError("Regrow opening differs")
    print(args.report, digest(args.report))


if __name__ == "__main__":
    main()
