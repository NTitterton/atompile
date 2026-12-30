"""Create and verify the two transfer inventories before model nomination."""

import argparse

from atompile.fetch import digest
from nanollm.workshop import trim_exchange as task


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("record", "verify", "check"))
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    cli.add_argument("--reserve-gb", type=float, default=12)
    args = cli.parse_args()
    path = task.PLAN
    if args.mode != "check":
        if args.mode == "record":
            if path.exists() or path.is_symlink():
                cli.error("Use a new inventory")
            task.cp.BUDGET(path.parent, args.reserve_gb, 2_000_000)
        plan = task.build(args.mode == "verify", args.workers)
        task.prior.storage.write_once(path, task.encode(plan), args.mode == "verify")
    pin = digest(path)
    _, rows = task.frozen(pin)
    panel = task.api.task.catalog(rows)
    print(pin, panel.stats(rows), flush=True)


if __name__ == "__main__":
    main()
