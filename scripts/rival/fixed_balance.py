"""Measure stationary torque and motion on the same four permanent assemblies."""

import argparse
import json
from pathlib import Path

import fixed_loads
import relax
import relax_results
import seat
import seat_results

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint, save
from nanollm.rival import seat_results as stats
from nanollm.workshop import fixed_load, permanent
from nanollm.workshop import load_motion as motion

OUT = Path("reports/fixed-load.json")
SENSITIVITY = Path("reports/fixed-relax.json")
MOVING = Path("artifacts/experiments/fixed-gears")


def inputs():
    pin = fixed_load.settings()["permanent"]
    return fixed_loads.prepared(pin), permanent.locked(permanent.SEAL, pin)


def chances(plan, doc, archive):
    wanted = motion.inputs(plan, doc)
    return motion.outcomes(
        wanted, motion.rows(archive, "panels"), motion.rows(archive, "measurements")
    )


def summary(plan, proof, rows, moving, missed):
    records = [json.loads(row["receipt"]) for row in rows["fixed"]]
    seat_results.verify_records(plan, proof, records)
    states = relax_results.parents(rows)["fixed"]
    count = sum(
        2 * r["receipt"]["initial"]["sites"]
        for r in records
        if r["receipt"]["result"]["status"] == "measured"
    )
    return dict(
        plan=fingerprint(plan),
        code=digest(Path(__file__)),
        reader=digest(Path(motion.__file__)),
        replay=fingerprint(proof),
        moving=moving,
        static=fingerprint(rows),
        vectors=count,
        physical=stats.subset_physical(states),
        **motion.compare(plan["study"], states, missed),
    )


def sensitivity(plan, before, book, proof, rows, pairs, missed):
    if fingerprint(plan) != before["plan"] or fingerprint(rows) != before["static"]:
        raise ValueError("Primary and extra tests refer to different assemblies")
    analysis, result = relax_results.evaluate(book, proof, rows, pairs)
    return dict(
        analysis,
        source=fingerprint(before),
        after=motion.compare(plan["study"], result["fixed"], missed),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=fixed_load.ROOT)
    cli.add_argument("--fixed-gears", type=Path, default=MOVING)
    cli.add_argument("--sha256")
    cli.add_argument("--continued", action="store_true")
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    report = SENSITIVITY if a.continued else OUT
    if a.verify and not report.is_file():
        raise FileNotFoundError(report)
    pin = (
        a.sha256
        or seat.read(Path("reports/experiments.json"))["snapshots"]["fixed-gears"]["sha256"]
    )
    db = Snapshot(a.fixed_gears, sha256=pin)
    plan, doc = inputs()
    failed = chances(plan, doc, db)
    rows = relax.fixed_rows(a.root, plan)
    result = summary(plan, seat.read(fixed_load.AUDIT), rows, pin, failed)
    if a.continued:
        if seat.read(OUT) != result:
            raise ValueError("Different primary result")
        root, schedule, audit = relax.paths("fixed")
        book = seat.read(schedule)
        pairs = list(relax_results.observed(root, book, (a.root, plan)))
        result = sensitivity(plan, result, book, seat.read(audit), rows, pairs, failed)
    save(report, result)
    print(report, digest(report))
    print((result["after"] if a.continued else result)["primary"])


if __name__ == "__main__":
    main()
