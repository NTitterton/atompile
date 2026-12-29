"""Record or verify how many equal-mass H16 patterns meet the lateral drift test."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import mixed_teeth as m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--record", action="store_true")
    action.add_argument("--verify", action="store_true")
    p.add_argument("--output", type=Path, default=Path("reports/mixed-teeth.json"))
    a = p.parse_args()
    if a.record and (a.output.exists() or a.output.is_symlink()):
        p.error("Supply a new output path")
    result = m.inventory()
    result["sources"] = {
        k.__name__: digest(Path(k.__file__)) for k in (m, m.s, m.c, m.rows, m.carve)
    }
    if a.record:
        import json

        with a.output.open("x") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")
    if m.s.read(a.output) != result:
        raise ValueError("Different inventory")
    print("checked", result["balance"]["within"], digest(a.output))


if __name__ == "__main__":
    main()
