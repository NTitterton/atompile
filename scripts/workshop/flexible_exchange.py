"""Declare the six parents or propose the physical changes from locked predictions."""

import argparse

from nanollm.workshop import flexible_exchange as f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("parents", "nominate"))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")
    p.add_argument("--selection")
    p.add_argument("--choices")
    p.add_argument("--reserve-gb", type=float, default=10)
    args = p.parse_args()
    if args.mode == "parents":
        if args.choices or args.selection:
            p.error("Parent selection does not accept predictions")
        dest, info = f.SELECT, f.selection()
    else:
        if not args.choices or not args.selection:
            p.error("Publish both --choices and --selection before nominations")
        dest, info = f.PLAN, f.nominate(args.selection, args.choices)
    f.g.BUDGET(dest.parent, args.reserve_gb, 2_000_000)
    f.write(dest, info, args.verify)


if __name__ == "__main__":
    main()
