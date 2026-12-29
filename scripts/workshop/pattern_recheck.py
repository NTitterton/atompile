"""Recompute selected Whole Pattern test drawings directly and on a finer grid."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import pattern_recheck as r


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--choices", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reserve-gb", type=float, default=10)
    action = p.add_mutually_exclusive_group(required=True)
    for mode in ("record", "verify", "pack", "check"):
        action.add_argument("--" + mode, action="store_true")
    a = p.parse_args()
    from nanollm.workshop import pattern_players

    note, _, (designs, _, _) = pattern_players.locked(a.choices)
    test = r.s.validate(a.root, "test", a.test)
    if test["seal"] != a.choices or note["ledger"] != test["ledger"]:
        p.error("Unmatched proposals or test grid")
    meta = r.binding(a.choices, a.test)
    if a.record or a.verify:
        r.run(a.root / "direct", designs, meta, a.verify, a.workers, a.reserve_gb)
    else:
        r.finish(a.root, meta, designs, a.check, a.reserve_gb)


if __name__ == "__main__":
    main()
