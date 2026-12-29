"""Freeze atom identities, exclusions and task inputs for Whole Pattern."""

import argparse

from nanollm.workshop import pattern_inputs as q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = q.make()
    if args.record and q.PLAN.exists():
        raise ValueError("Use a new record")
    q.scan.write_once(q.PLAN, q.WRITE(data), args.verify)
    pin = q.digest(q.PLAN)
    if q.restore(pin) != data:
        raise ValueError("Nonportable record")
    print(pin, data["neighborhoods"], len(data["drift_ids"]))


if __name__ == "__main__":
    main()
