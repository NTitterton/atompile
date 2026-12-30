"""Check the observed five-tooth improvement against additive alternatives."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from atompile import tooth_interactions as tests
from atompile.fetch import digest

if __package__:
    from . import fixed_rim_view as view
else:
    import fixed_rim_view as view

scores, study, c = view.scores, view.study, view.c
TRAINING = "5cc78467b810c78b6cb96398369094903d83d5218c40878ad9991e6704eba3ca"
FIRST = Path("reports/fixed-rim-interactions.json")
SECOND = Path("reports/fixed-rim-transfer.json")


def training(root, words, verify):
    # Two routes from the public readings to all 77,824 costs.
    db = study.tables.evidence(root, sha256=study.ARCHIVE)
    if verify:
        return np.array(
            [
                [c.square(panel.at(word)).sum(0) for word in words]
                for panel in (study.tables.panel(db, "train", i) for i in range(64))
            ]
        ).transpose(1, 0, 2)
    table, _ = study.inventory(db)
    terms = table.reshape(-1, 16, 256)
    return np.array([study.search.costs(terms, word) for word in words]).reshape(-1, 64, 38)


def analyze(info, rows, summary, test):
    words, positions = info["subsets"], info["positions"]
    loads = info["loads"] if test else c.torques("train")
    scale = scores.SCALE if test else c.DENOM
    if rows.shape != (32, 64, len(loads)):
        raise ValueError("Need every cost")
    for word, x, stamp in zip(words, rows, summary, strict=True):
        site, load = divmod(int(x.argmax()), len(loads))
        w = stamp["witness"]
        if (
            word != w.get("word", word)
            or int(x.max()) != stamp["worst_ticks"]
            or sum(map(int, x.flat)) != stamp["mean_ticks_sum"]
            or site != w["site"]
            or loads[load] != w["torque"]
        ):
            raise ValueError("Mismatched outcomes")
    panel = rows.reshape(len(words), -1)
    result = tests.analyze(panel, words)
    return dict(
        version="fixed-rim-interactions-1",
        plan=view.SEAL,
        cost_source=digest(scores.ROWS) if test else study.ARCHIVE,
        summary=digest(scores.REPORT) if test else TRAINING,
        algorithm=digest(Path(tests.__file__)),
        order=positions,
        words=words,
        loads=list(loads),
        ticks_per_unit=scale,
        result=result,
    )


def check(root, pin, verify):
    info, fixed = view.roster()
    words = info["subsets"]
    if pin:
        if digest(scores.REPORT) != pin:
            raise ValueError("Different published test results")
        doc = scores.check(view.m.WINNER, view.SEAL)
        panels = scores.saved()
        rows = np.array([[p[w]["cost"] for p in panels] for w in words], dtype=np.int64)
        receipt = analyze(info, rows, doc["subsets"], True)
        path = SECOND
    else:
        doc = study.sweep.verify_file(view.TRAINING, TRAINING)
        view.endpoints(doc, info, fixed)
        summary = [doc["subsets"][w] for w in words]
        receipt = analyze(info, training(root, words, verify), summary, False)
        path = FIRST
    study.sweep.record(path, receipt, verify)
    return receipt


def main():
    args = argparse.ArgumentParser(description=__doc__)
    phase = args.add_mutually_exclusive_group(required=True)
    phase.add_argument("--archive", type=Path)
    phase.add_argument("--result-sha256")
    mode = args.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    opts = args.parse_args()
    if opts.result_sha256 == "":
        args.error("Need a test result digest")
    check(opts.archive, opts.result_sha256, opts.verify)


if __name__ == "__main__":
    main()
