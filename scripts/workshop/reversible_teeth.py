"""Enumerate competitive, balanced tooth patterns and freeze three comparison arms."""

from argparse import ArgumentParser

from nanollm.workshop import reversible_search as s


def main():
    cli = ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    cli.add_argument("--reserve-gb", type=float, default=10)
    args = cli.parse_args()
    s.old.a.m.f.budget(s.PLAN.parent, args.reserve_gb, 60_000_000)
    doc = s.choose(args.verify, args.reserve_gb)
    s.old.s.record(s.PLAN, doc, args.verify)
    s.nominations(s.digest(s.PLAN))


if __name__ == "__main__":
    main()
