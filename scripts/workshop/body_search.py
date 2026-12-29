"""Search public H16 carbon graphs under a paired mass cap, without running dynamics."""

import argparse
import json
from pathlib import Path

from nanollm.workshop import body_cuts as search


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--record", type=Path)
    mode.add_argument("--verify", type=Path)
    p.add_argument("--history", type=Path)
    args = p.parse_args()
    results, trace = search.generation()
    if args.verify and results != json.loads(args.verify.read_bytes()):
        raise ValueError("Different body search")
    for label in ("reference", "circular", "ring", "selected"):
        search.recover(results, label)
        print(
            label, {k: v for k, v in results[label].items() if k not in ("slots", "carbon_sha256")}
        )
    print(results["grid"], results["updates"], results["restricted"])
    if args.record:
        with args.record.open("x", encoding="utf-8") as f:
            json.dump(results, f, indent=2, allow_nan=False)
            f.write("\n")
    if args.history:
        with args.history.open("xb") as f:
            f.write(search.encode(trace))


if __name__ == "__main__":
    main()
