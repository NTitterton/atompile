"""Build fresh gear menus, reverse all submissions and require two identical inventories."""

import argparse

from atompile.fetch import digest
from nanollm.workshop import new_wheels as w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record", "verify", "check"))
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    args = p.parse_args()
    if args.mode != "check":
        repeat = args.mode == "verify"
        if not repeat:
            if any(k.exists() or k.is_symlink() for k in (w.PLAN, w.BODIES)):
                p.error("Use a fresh inventory")
            w.cp.BUDGET(w.PLAN.parent, args.reserve_gb, 15_000_000)
        report, blob = w.record(*w.produce(repeat, args.workers))
        w.storage.write_once(w.BODIES, blob, repeat)
        w.storage.write_once(w.PLAN, w.t.canonical(report), repeat)
    pin = digest(w.PLAN)
    parents, rows = w.frozen(pin)
    print(pin, w.a.game.catalog(rows).stats(rows), len(parents), flush=True)


if __name__ == "__main__":
    main()
