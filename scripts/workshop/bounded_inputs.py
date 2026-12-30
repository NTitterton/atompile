"""Freeze the common prompt and check every completion for all players."""

import argparse
from pathlib import Path

from nanollm.workshop import bounded_inputs as b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record", "verify"))
    p.add_argument("--plan", required=True)
    p.add_argument("--checkpoints", type=Path, required=True)
    p.add_argument("--reserve-gb", type=float, default=10)
    args = p.parse_args()
    verify = args.mode == "verify"
    if not verify:
        if b.TOKENS.is_symlink() or b.TOKENS.exists():
            p.error("Need a new dictionary")
        b.w.cp.BUDGET(b.TOKENS.parent, args.reserve_gb, 50000)
    _, _, batch = b.prepare(args.checkpoints, args.plan)
    b.w.storage.write_once(b.TOKENS, b.t.canonical(batch.plan), verify)
    pin = b.digest(b.TOKENS)
    print(pin, batch.plan["distinct"], batch.plan["familiar"], flush=True)


if __name__ == "__main__":
    main()
