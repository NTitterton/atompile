"""Repeat the exact search over mixed and repeating patterns and fix submissions."""

import argparse
import json
from pathlib import Path

from nanollm.workshop import tooth_patterns as t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", required=True)
    p.add_argument("--output", type=Path, default=t.PICKS)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = t.generate(a.seal)
    if a.record:
        with a.output.open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")
    key = t.digest(a.output)
    if t.restore(key, a.output) != result:
        raise ValueError("Changed winners or scores")
    print("checked", len(result["drawings"]), "patterns", key)


if __name__ == "__main__":
    main()
