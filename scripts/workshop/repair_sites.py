"""Recreate per-site one-tooth comparisons from the released scores on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

from atompile import repair_sites as a
from atompile.fetch import digest
from nanollm.workshop import one_tooth_measure as score
from nanollm.workshop.body_cuts import encode
from nanollm.workshop.tooth_scan import write_once

REPORT = Path("reports/repair-sites.json")


def record(pin, reserve):
    summary = score.b.sweep.verify_file(score.OUT, pin)
    related = [summary["related"][order] for order in a.q.ORDERS]
    if pin != score.grade(
        summary["choices"], summary["observations"], related, None, True, reserve
    ):
        raise ValueError("Scores changed")
    # The grading pass has checked actions against both copies of the logits,
    # validated each row and matched its ID with the probe and answer catalog.
    rows = score.b.restore(score.DETAIL)
    note = json.loads(score.players.PICKS.read_bytes())
    costs = np.stack([row["costs"] for row in rows])
    return dict(
        version="repair-sites-1",
        scores=pin,
        choices=summary["choices"],
        code=digest(Path(__file__)),
        analysis=digest(Path(a.__file__)),
        effects=digest(Path(a.training.__file__)),
        **a.study(costs, note["picks"], summary["results"]["primary"]),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scores", required=True)
    cli.add_argument("--reserve-gb", type=float, default=10.0)
    actions = cli.add_mutually_exclusive_group(required=True)
    actions.add_argument("--record", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.record and REPORT.exists():
        cli.error("Give each new comparison a new file")
    doc = record(args.scores, args.reserve_gb)
    write_once(REPORT, encode(doc), args.verify)
    print(digest(REPORT))


if __name__ == "__main__":
    main()
