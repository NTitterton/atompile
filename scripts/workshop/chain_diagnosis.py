"""Reproduce the retrospective endpoint substitutions from two released snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile import chain_diagnosis as diag
from atompile.fetch import digest
from nanollm.workshop.tooth_scan import write_once

OUTPUT = Path("reports/chain-diagnosis.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=diag.db.DIRECTORY)
    parser.add_argument("--weights", type=Path, default=diag.lookup.SNAPSHOT)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.record and (OUTPUT.exists() or OUTPUT.is_symlink()):
        parser.error("No overwriting an existing result")
    data = diag.report(args.dataset, args.weights)
    write_once(OUTPUT, diag.api.canonical(data), not args.record)
    print(digest(OUTPUT), data["shared_labels"], flush=True)
    for k, v in data["results"].items():
        for mode, batch in v.items():
            print(k, mode, [batch["rankings"][key]["passed"] for key in diag.POLICIES], flush=True)


if __name__ == "__main__":
    main()
