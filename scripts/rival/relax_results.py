"""Sensitivity of static and joint pass counts to another local relaxation."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import hold_and_turn as motion
import numpy as np
import relax
import seat
import seat_results as records

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint, save
from nanollm.rival import relaxation, repair_load
from nanollm.rival import seat_results as stats

OUT = Path("reports/static-relax.json")
PAIRED = Path("reports/hold-and-turn.json")


def parents(panels):
    return {
        split: [json.loads(row["receipt"])["receipt"]["result"] for row in table]
        for split, table in panels.items()
    }


def difference(old, item, book, i):
    """Every archived observation contributes once, even if multiple policies used it."""
    record, arrays = item
    prior, original = old
    solver = record["receipt"]["solver"]
    relaxation.verify_prefix(original, solver, arrays)
    job = book["study"]["jobs"][i]
    if (
        record["key"] != fingerprint(book)
        or record["task"] != prior["task"]
        or job["record"] != fingerprint(prior)
    ):
        raise ValueError("Different prior design or application")

    def state(vectors):
        h = vectors["history"]
        return h[int(h[:, 2].argmin())]

    start = state(original)
    end = state(arrays)
    return dict(
        split=job["split"],
        trial=job["trial"],
        restart=i,
        original=float(start[3]),
        current=float(end[3]),
        additional_iterations=solver["iterations"],
        evaluations=solver["extra"],
        stop=solver["criterion"],
        delta_rad=float(end[1] - start[1]),
        max_shift_a=float(np.linalg.norm(arrays["loaded"] - original["loaded"], axis=1).max()),
        drop_ev=float(start[2] - end[2]),
        failed=record["receipt"]["result"]["failed"],
    )


def evaluate(book, proof, panels, pairs):
    rows = [item[0] for _, item in pairs]
    records.verify_records(book, proof, rows)
    if book != relax.plan(book["group"], panels):
        raise ValueError("Different population of numerical restarts")
    details = []
    result = parents(panels)
    for i, (before, after) in enumerate(pairs):
        row = difference(before, after, book, i)
        if (
            not all(
                math.isfinite(row[k])
                for k in ("original", "current", "delta_rad", "drop_ev", "max_shift_a")
            )
            or row["drop_ev"] < 0
        ):
            raise ValueError("Wrong force, energy or angle")
        target = result[row["split"]][row["trial"]]
        if target != before[0]["receipt"]["result"] or not relaxation.eligible(target):
            raise ValueError("Unrelated starting point")
        result[row["split"]][row["trial"]] = after[0]["receipt"]["result"]
        details.append(row)
    summary = dict(
        protocol=book["protocol"],
        plan=fingerprint(book),
        replay=fingerprint(proof),
        code=digest(Path(__file__)),
        records=details,
        status=dict(Counter(r["stop"] for r in details)),
        evaluations=sum(r["evaluations"] for r in details),
        passed=sum(not r["failed"] for r in details),
        errors={
            k: max(m[k] for m in proof["checks"]) for k in (proof["checks"][0] if details else [])
        },
        spread={
            k: stats.spread([r[k] for r in details])
            for k in ("original", "current", "delta_rad", "max_shift_a", "drop_ev")
        },
    )
    return summary, result


def joint(initial, group):
    rows = []
    for x in initial["records"]:
        signed = [group[i] for i in x["static_ids"]]
        failures = [
            dict(direction=s, checks=row["failed"])
            for s, row in zip((1, -1), signed, strict=True)
            if not row["accepted"]
        ]
        rows.append(dict(x, failures=failures))
    if sorted(i for x in rows for i in x["static_ids"]) != list(range(len(group))):
        raise ValueError("Unused or duplicated signed tests")
    return dict(
        distinct=motion.summarize(rows),
        policies={
            p: motion.summarize(x for x in rows if p in x["players"]) for p in initial["policies"]
        },
        records=rows,
    )


def static_report(book, proof, panels, pairs, initial):
    if initial["static"] != relaxation.settings()["published"]:
        raise ValueError("Use the signed positions of the original motion comparison")
    old = parents(panels)
    if (initial | joint(initial, old["repair"])) != initial:
        raise ValueError("Different original motion comparison")
    summary, new = evaluate(book, proof, panels, pairs)

    def counts(states):
        test = stats.analysis(
            seat.read(Path("reports/static-load-plan.json"))["study"], states["test"]
        )
        repaired = repair_load.describe(
            seat.read(Path("reports/repair-load-plan.json"))["study"], states["repair"]
        )
        return dict(
            passed={k: sum(r["accepted"] for r in rows) for k, rows in states.items()},
            rivals={
                width: {
                    tag: {kind: data["designs"][tag][kind]["both"] for kind in ("chosen", "intact")}
                    for tag in ("original", "direct", "league")
                }
                for width, data in test["supports"].items()
            },
            repaired={k: v["both"] for k, v in repaired["counts"].items()},
            joint=joint(initial, states["repair"]),
        )

    return dict(**summary, motion=fingerprint(initial), before=counts(old), after=counts(new))


def observed(root, book, source):
    for i, key, args in seat.tasks(book):
        previous = relax.original(source, book["study"]["jobs"][i], args)
        record, _, arrays = seat.collect(root / f"trial-{i:04}", key, args)
        yield previous, (record, arrays)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=relax.STATIC)
    p.add_argument("--report", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    root, schedule, audit = relax.paths("static")
    data = Snapshot(a.source, sha256=relaxation.settings()["published"])
    book = seat.read(schedule)
    result = static_report(
        book,
        seat.read(audit),
        relax.earlier(data),
        list(observed(root, book, data)),
        seat.read(PAIRED),
    )
    if a.verify and not a.report.is_file():
        raise FileNotFoundError(a.report)
    save(a.report, result)
    print(a.report, digest(a.report), result["passed"], "resolved")


if __name__ == "__main__":
    main()
