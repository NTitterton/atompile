"""Record or check the flanking-tooth pilot, sealed choices, scores and step check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile import inspection_checks as refine
from atompile import launch_refinement
from atompile import tooth_context as model
from atompile.fetch import digest

grades, c, p = refine.grades, model.c, model.p
PILOT = Path("reports/tooth-context-pilot.json")
PICKS = Path("reports/tooth-context-choices.json")
OUT = Path("reports/tooth-context.json")
FINE = Path("reports/inspection-steps.json")
STEPS = Path("reports/tooth-context-steps.json")


def ballots(pin, inspection):
    cfg = model.settings()
    note = c.bound(PICKS, pin)
    if (
        note["protocol"] != model.PIN
        or note["model"] != digest(Path(model.__file__))
        or note["inspection"] != inspection
        or note["reader"] != c.source()
        or note["runner"] != digest(Path(__file__))
    ):
        raise ValueError("Use the locked probes and scoring implementation")
    panel, seen, original = c.verify_picks(cfg["panel"], inspection)
    votes = {
        k: c.unpacked(v, np.uint8, (p.EVAL, c.D)).astype(np.int64)
        for k, v in note["choices"].items()
    }
    model.check(votes, seen)
    if note["seen"] != c.dev.mark(seen) or any(
        not np.array_equal(votes[k], original["observed"]["tester"][k])
        for k in ("margin", "ridge", "league")
    ):
        raise ValueError("Changed controls")
    return panel, seen, votes


def compare(hits):
    if set(hits) != set(model.NAMES) or any(
        q.shape[0] not in (p.EVAL, refine.N) for q in hits.values()
    ):
        raise ValueError("All players and drafts required")
    pairs = [
        model.MAIN,
        ("adjacent", "margin"),
        ("adjacent-league", "league"),
        ("adjacent-league", "adjacent-ridge"),
        ("adjacent-ridge", "second-ridge"),
        ("adjacent-ridge", "third-ridge"),
    ]
    tests = {a + "-minus-" + b: grades.paired(hits[a], hits[b]) for a, b in pairs}
    rates = {k: grades.rate(v) for k, v in hits.items()}
    out = dict(tests=tests, counts=rates)
    left, right = (hits[k] for k in model.MAIN)
    if len(left) == p.EVAL:
        out["interval"] = grades.interval(left.sum(1) - right.sum(1), p.BOOTSTRAP)
    return out


def grade(args):
    panel, seen, probes = ballots(args.choices, args.inspection)
    ref = c.bound(p.REPORT, args.result)
    if (
        ref["picks"] != args.inspection
        or ref["plan"] != model.settings()["panel"]
        or ref["initial"] != digest(p.INIT)
    ):
        raise ValueError("Unmatched One Inspection run")
    new = c.measured(panel, "alternatives", ref["alternatives"], args.inspection)
    lost = (seen[:, None, :] > 0) & (new == 0)
    hits = {k: p.r.hits(lost, v) for k, v in probes.items()}
    doc = compare(hits)
    if grades.paired(hits["league"], hits["ridge"]) != ref["observed"]["league_versus"]["ridge"]:
        raise ValueError("Changed benchmark comparison")
    return dict(
        version="tooth-context-1",
        choices=args.choices,
        reference=args.result,
        **doc,
        possible=grades.rate(lost.any(2)),
        hits={k: grades.write_hits(v) for k, v in hits.items()},
    )


def finer(args):
    panel, _, probes = ballots(args.choices, args.inspection)
    main = c.bound(OUT, args.result)
    doc = c.bound(FINE, args.fine)
    rows = [p.game.edits(w) for w in panel["drafts"][: refine.N]]
    if (
        main["choices"] != args.choices
        or doc["protocol"] != p.PIN
        or doc["submissions"] != args.inspection
        or doc["names"] != [w for row in rows for w in row]
    ):
        raise ValueError("Mismatched inspection panel")
    frames = p.h.neighbor_results.archive(
        FINE.with_name(FINE.name + ".gz"), doc["archive"], 6_000_000
    )
    if p.game.stamp(frames) != doc["payload"]:
        raise ValueError("Mismatched launch records")
    fine = launch_refinement.read(frames, doc["names"])
    pairs = {k: v[: refine.N] for k, v in probes.items()}
    summary, hits = refine.evaluate(refine.forecast(rows, pairs, fine))
    for key in refine.COMPARE:
        if summary[key]["primary"] != doc["results"]["scores"][key]["primary"]:
            raise ValueError("Changed reference probes")
    first = {k: grades.read_hits(raw, p.EVAL)[: refine.N] for k, raw in main["hits"].items()}
    return dict(
        version="tooth-context-steps-1",
        reference=args.fine,
        study=args.result,
        original=compare(first),
        counts={s: compare(hits[s]) for s in hits},
        summary=summary,
        survived=refine.compare(hits["both"], first),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    names = dict(pilot=PILOT, forecast=PICKS, grade=OUT, steps=STEPS)
    ap.add_argument("stage", choices=names)
    for k in ("pilot", "inspection", "choices", "result", "fine"):
        ap.add_argument("--" + k)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    path = names[args.stage]
    if path.is_symlink() or path.exists() == args.write:
        ap.error("Write new files or verify existing ones")
    if args.stage == "pilot":
        receipt = model.pilot(reverse=not args.write)
    elif args.stage == "forecast":
        pilot = c.bound(PILOT, args.pilot)
        if pilot["protocol"] != model.PIN or pilot["source"] != digest(Path(model.__file__)):
            raise ValueError("Different pilot")
        receipt = dict(
            **model.forecasts(args.inspection, reverse=not args.write),
            pilot=args.pilot,
            runner=digest(Path(__file__)),
        )
    elif args.stage == "grade":
        receipt = grade(args)
    else:
        receipt = finer(args)
    data = c.write(receipt)
    if len(data) > 2_000_000 or json.loads(data) != receipt:
        raise ValueError("Oversized or malformed result")
    if args.write:
        with path.open("xb") as f:
            f.write(data)
    if data != path.read_bytes():
        raise ValueError("Changed result")
    print(path, len(data), digest(path))


if __name__ == "__main__":
    main()
