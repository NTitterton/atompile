"""Package replayable atomic edits, supervised tournaments and live language-model matches."""

import argparse
import json
from pathlib import Path

from atompile.assemblies import build

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/synthesis"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/assemblies"))
    p.add_argument("--config", type=Path, default=Path("configs/synthesis.json"))
    p.add_argument(
        "--nominal",
        action="store_true",
        help="Include only the teacher motions and non-test requests",
    )
    args = p.parse_args()
    doc = build(
        args.root, args.dest, json.loads(args.config.read_bytes()), complete=not args.nominal
    )
    print(doc["counts"])
