"""Regrade Sectors on CPU without the checkpoint or the simulator."""

import argparse
import json
from pathlib import Path

import numpy as np

from atompile import sector_results as results
from atompile import sectors as game
from atompile.fetch import digest
from nanollm.workshop import sector_answers as a


def checked(stage):
    rows = a.menus(stage)
    data = a.load(stage, rows)
    return rows, [a.validate(r, q) for r, q in zip(rows, data, strict=True)]


def grade(seal):
    a.seal("test", seal)
    decisions = json.loads(a.CHOICES.read_bytes())
    training, values = checked("train")
    rules = game.Rules([game.observe(x) for x in training], [game.outcomes(x) for x in values])
    ref = json.loads(a.FIT.read_bytes())
    if not np.allclose(rules.weights, ref["ridge"], rtol=0, atol=1e-10):
        raise ValueError("Different regression")
    evaluation, observed = checked("test")
    if rules.controls([game.observe(x) for x in evaluation]) != decisions["controls"]:
        raise ValueError("Changed control actions")
    summary = results.grade(evaluation, observed, decisions)
    return dict(
        version="sectors-v1",
        menus=a.MENUS,
        protocol=a.CONFIG,
        choices=seal,
        test=digest(a.TEST),
        training=digest(a.TRAIN),
        fit=digest(a.FIT),
        grader=digest(Path(__file__)),
        analysis=digest(Path(results.__file__)),
        game=digest(Path(game.__file__)),
        **summary,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seal", required=True)
    p.add_argument("--report", type=Path, default=a.REPORT)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.record and args.report.exists():
        p.error("Choose a new file")
    doc = grade(args.seal)
    if args.record:
        with args.report.open("x") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    elif a.c.encode(doc) != a.c.encode(json.loads(args.report.read_bytes())):
        raise ValueError("Different Sectors results")
    print(digest(args.report))


if __name__ == "__main__":
    main()
