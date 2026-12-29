"""Commit all drawings for the local force check before measuring responses."""

import argparse
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import flex_panel as panel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=panel.PLAN)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = p.parse_args()
    doc = panel.plan()
    if args.record:
        with args.plan.open("x") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    elif doc != json.loads(args.plan.read_bytes()):
        raise ValueError("Different panel")
    print(digest(args.plan), len(doc["items"]), len(doc["fixture"]))


if __name__ == "__main__":
    main()
