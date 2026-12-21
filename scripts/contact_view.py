"""Create an offline view of the three force models on capped gear contacts."""

import argparse
from pathlib import Path

from nanollm.gears.contact_view import build

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--source", type=Path, default=Path("artifacts/atompile/contacts"))
    args = p.parse_args()
    print(build(args.source, args.output), "fragments", args.output)
