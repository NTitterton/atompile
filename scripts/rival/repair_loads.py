"""Test a fixed prefix of 120B, 95B, rule and opening deployments under load."""

from __future__ import annotations

import argparse
from pathlib import Path

import seat
import seat_results as checks

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint, save
from nanollm.rival import repair_load as exp

PLAN = Path("reports/repair-load-plan.json")
AUDIT = Path("reports/repair-load-replay.json")
OUT = Path("reports/repair-load.json")


def summary(plan, proof, rows):
    checks.verify_records(plan, proof, rows)
    signals = [r["receipt"]["result"] for r in rows]
    totals = exp.describe(plan["study"], signals)
    vectors = 2 * sum(
        r["receipt"]["initial"]["sites"]
        for r in rows
        if r["receipt"]["result"]["status"] == "measured"
    )
    return dict(
        selection=plan["selection"],
        controls=plan["controls"],
        plan=fingerprint(plan),
        code=digest(Path(__file__)),
        checks=fingerprint(proof),
        vectors=vectors,
        **totals,
    )


def prepared(sha, controls):
    sequence = exp.plan(sha, controls)
    if seat.read(PLAN) != sequence:
        raise ValueError("Different repair selection or installation schedule")
    return sequence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "run", "replay", "verify", "summary"))
    p.add_argument("--sha256", required=True)
    p.add_argument("--control-sha256", required=True)
    p.add_argument("--root", type=Path, default=exp.ROOT)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not 1 <= a.reserve_gb <= 1e5 or a.verify and a.stage != "summary":
        p.error("Use a positive disk reserve. Only summary accepts --verify.")
    if a.stage == "plan":
        v = exp.plan(a.sha256, a.control_sha256)
        save(PLAN, v)
        print(PLAN, digest(PLAN), len(v["study"]["jobs"]), "distinct starts")
        return
    v = prepared(a.sha256, a.control_sha256)
    if a.stage == "run":
        for i, key, args in seat.tasks(v):
            seat.measure(a.root, i, key, args, a.reserve_gb)
        return
    if a.stage in ("replay", "verify"):
        seat.audit(a.root, v, a.stage == "replay", AUDIT)
        return
    result = summary(v, seat.read(AUDIT), list(checks.observations(a.root, v)))
    if a.verify:
        if seat.read(OUT) != result:
            raise ValueError("Different physical comparison")
    else:
        save(OUT, result)
    print(result["primary"])


if __name__ == "__main__":
    main()
