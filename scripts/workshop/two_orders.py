"""Freeze the order-averaged proposals and regrade them from released measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from atompile import two_orders as q
from atompile.fetch import digest
from nanollm.workshop.tooth_scan import write_once

if __package__:
    from . import grade_exchange as old
else:
    import grade_exchange as old

CHOICES = "b4d5ce1536361d48f56b7d722c925ef342d7b0981da32741374ea65ccfc773ba"
PICKS = Path("reports/two-orders-choices.json")
RESULT = Path("reports/two-orders.json")


def decisions():
    note, raw, cases, _ = old.players.locked(CHOICES)
    actions = note["answers"]
    options = q.proposals([r for _, r in cases], actions, raw)
    if len(cases) != 440:
        raise ValueError("Unexpected number of active drawings")
    return (
        dict(
            version="two-orders-proposals-1",
            source=CHOICES,
            player=digest(Path(q.__file__)),
            script=digest(Path(__file__)),
            **options,
        ),
        cases,
        actions,
    )


def score(expected, pin, result):
    if (
        not pin
        or not result
        or digest(PICKS) != pin
        or old.REPORT.is_symlink()
        or digest(old.REPORT) != result
    ):
        raise ValueError("Need both the public decision receipt and full physical study")
    proposed, cases, choices = expected
    write_once(PICKS, q.game.canonical(proposed), True)
    recorded = json.loads(old.REPORT.read_bytes())
    raw = old.archived()
    if (
        recorded["choices"] != CHOICES
        or recorded["program"] != digest(Path(old.__file__))
        or recorded["scoring"] != digest(Path(q.prior.__file__))
        or recorded["raw"] != hashlib.sha256(raw).hexdigest()
    ):
        raise ValueError("Mismatched grades")
    data = old.load(raw, cases)
    summary = q.grade(cases, data, choices, proposed)
    return dict(version="two-orders-1", choices=pin, report=result, **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("choose", "grade"))
    parser.add_argument("--choices")
    parser.add_argument("--report")
    parser.add_argument("--reserve-gb", type=float, default=10)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    new = args.stage == "choose"
    dest = PICKS if new else RESULT
    if new and (args.choices or args.report) or dest.is_symlink() or dest.exists() != args.verify:
        parser.error("Check the stage, receipt paths and build mode")
    expected = decisions()
    data = expected[0] if new else score(expected, args.choices, args.report)
    encoded = q.game.canonical(data)
    if args.record:
        old.g.BUDGET(dest.parent, args.reserve_gb, len(encoded))
    write_once(dest, encoded, args.verify)
    print(digest(dest), len(encoded), flush=True)


if __name__ == "__main__":
    main()
