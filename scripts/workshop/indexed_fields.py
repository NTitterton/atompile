"""Measure the indexed tooth fields twice, then commit the checksums."""

import argparse

from nanollm.workshop import indexed_fields as m


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("measure", "repeat", "record", "verify"))
    cli.add_argument("--root", type=m.Path, default=m.ROOT)
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    cli.add_argument("--reserve-gb", type=float, default=10)
    args = cli.parse_args()
    if args.action in ("measure", "repeat"):
        m.measure(args.root, args.workers, args.action == "repeat", args.reserve_gb)
        return
    m.f.budget(m.REPORT.parent, args.reserve_gb, 1_000_000)
    if args.action == "record" and m.REPORT.exists():
        cli.error("Need a fresh receipt")
    info = m.ledger(args.root, m.provenance())
    m.write_once(m.REPORT, m.motion.c.encode(info), args.action == "verify")
    print(m.digest(m.REPORT), info["bytes"], max(info["maximum_scaled_error"]), flush=True)


if __name__ == "__main__":
    main()
