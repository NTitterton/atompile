"""Test every exchange twice in separate runs. Defer reading scores until both ballots are frozen."""

import argparse
from pathlib import Path

from nanollm.workshop import new_loads as l


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record", "repeat", "collect", "verify", "check"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--picks")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    p.add_argument("--reserve-gb", type=float, default=12)
    a = p.parse_args()
    if a.mode in ("record", "repeat"):
        if a.picks:
            p.error("The moves to measure are independent of all predictions")
        l.measure(a.plan, a.mode, a.root, a.reserve_gb, a.workers)
        return
    if not a.picks:
        p.error("Seal the choices first")
    if a.mode != "check":
        repeat = a.mode == "verify"
        if not repeat:
            if any(k.exists() or k.is_symlink() for k in (l.REPORT, l.TABLE)):
                p.error("Expected new records")
            l.w.cp.BUDGET(l.REPORT.parent, a.reserve_gb, 5_000_000)
        info, data = l.records(a.plan, a.picks, a.root)
        l.w.storage.write_once(l.TABLE, data, repeat)
        l.w.storage.write_once(l.REPORT, l.t.canonical(info), repeat)
    pin = l.digest(l.REPORT)
    print(pin, l.measured(a.plan, a.picks, pin).shape, flush=True)


if __name__ == "__main__":
    main()
