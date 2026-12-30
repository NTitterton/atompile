"""Score a path of full 16-digit gear drawings on a fixed, stationary torque table.

Give the intermediate drawings only, in order from SOURCE to TARGET. The
default input is the signed table in a research checkout. Use --tables
for a local copy of the released contact and exclusion tables instead.
"""

import argparse
import gzip
import json
from pathlib import Path

from atompile import tooth_path as puzzle
from atompile.fetch import digest

LIBRARY = "36441e12f9c859d228e8ff37f10620d7c8a13c06e36b65aecb84280d394ce70a"


def inputs(root):
    if root is not None:
        return puzzle.t.problem(puzzle.t.evidence(root))
    header = Path("reports/angle-library.json")
    contacts = Path("reports/angle-library.json.gz")
    ledger = Path("reports/pattern-inputs.json")
    if digest(header) != LIBRARY:
        raise ValueError("Incorrect local measurements")
    info = json.loads(header.read_bytes())
    if digest(contacts) != info["sha256"] or digest(ledger) != info["ledger"]:
        raise ValueError("Incorrect local angular data")
    with gzip.open(contacts, "rb") as stream:
        rows = json.load(stream)
    return rows, puzzle.q.game.balance(json.loads(ledger.read_bytes())["drift_ids"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edits", required=True, type=int, choices=(1, 2, 3))
    parser.add_argument("--tables", type=Path)
    parser.add_argument("intermediates", nargs="*")
    args = parser.parse_args()
    path = [puzzle.SOURCE, *args.intermediates, puzzle.TARGET]
    try:
        report = puzzle.score(inputs(args.tables), path, args.edits)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
