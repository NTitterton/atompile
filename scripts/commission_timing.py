"""Identify when the sealed warm commissioning runs first lost tracking.

This is a retrospective diagnostic. Reuse the same 64 installations, programs,
contact laws and starting teeth. Do not fit or select another policy.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from atompile import commission
from atompile.fetch import digest
from nanollm.gears import large, tournament
from nanollm.transmission import commission as study
from nanollm.transmission import coupled

HORIZONS = (8, 32, 96)
FIELDS = ("peak_phase_teeth", "late_throughput", "credit", "load_work_ev", "peak_reaction_nn")


def prefix(trace, result, pitches):
    """Rescore a complete, warm prefix at the original step and target speed."""
    n = len(trace) - 1
    total = result["pitches"]
    if (
        result["status"] != "completed"
        or result["cold"]
        or n != result["requested_steps"]
        or not 0 < pitches <= total
        or n * pitches % total
    ):
        raise ValueError("A complete warm trajectory with integral pitch boundaries is required")
    end = n * pitches // total
    cfg = dict(
        result,
        requested_steps=end,
        pitches=pitches,
        ideal_work_ev=result["ideal_work_ev"] * pitches / total,
    )
    return coupled.metrics(trace[: end + 1], cfg)


def assess(observed, reference):
    if (
        observed["failures"] != reference["failures"]
        or observed["steps"] != reference["steps"]
        or any(
            not math.isclose(observed[f], reference[f], abs_tol=1e-6, rel_tol=1e-6) for f in FIELDS
        )
    ):
        raise ValueError("Replay differs from original commissioning measurement")


def first_excursion(trace):
    above = np.flatnonzero(np.abs(trace[:, coupled.COLUMNS.index("phase_teeth")]) > 0.30)
    return int(above[0]) if len(above) else None


def replay(item):
    spec, i, name, code, rows, exact = item
    op = spec["plan"]["conditions"]
    key = ("test", i, "warm", code)
    move, start, point, pitches = study.request(spec, key)
    mesh, mount = large.build(spec["plan"], move, start)
    d, trace = coupled.run(
        mesh,
        mount,
        point,
        stiffness=op["stiffness_n_m"],
        zeta=op["damping_ratio"],
        cold=False,
        pitches=pitches,
        record=True,
    )
    study.verify(spec, key, d)
    ref = rows[i, "warm", code]
    if trace is None or d["status"] != "completed" or pitches != HORIZONS[-1]:
        raise ValueError("Expected complete three-turn trajectory")
    assess(d, ref)
    same = study.fingerprint(d) == ref["sha256"]
    if exact and not same:
        raise ValueError("Full run does not match original hash")
    step = first_excursion(trace)
    segments = {}
    for h in HORIZONS:
        q = prefix(trace, d, h) if h != pitches else d
        if h == 8 and name == "control":
            assess(q, rows[i, "read", code])
        if ("phase" in q["failures"]) != (step is not None and step <= q["steps"]):
            raise ValueError("Timing and prefix disagree")
        segments[str(h)] = dict(
            failures=q["failures"], phase=q["peak_phase_teeth"], late=q["late_throughput"]
        )
    return dict(setup=i, policy=name, code=code, exact=same, first_step=step, prefixes=segments)


def summarize(records):
    out = {}
    for name in ("control", "recommended"):
        cases = [r for r in records if r["policy"] == name]
        results = {}
        for h in HORIZONS:
            panel = [r["prefixes"][str(h)] for r in cases]
            final = [r["prefixes"][str(HORIZONS[-1])] for r in cases]
            results[str(h)] = dict(
                passes=sum(not q["failures"] for q in panel),
                failures=dict(Counter(f for q in panel for f in q["failures"])),
                passed_then_failed=sum(
                    not q["failures"] and bool(v["failures"])
                    for q, v in zip(panel, final, strict=True)
                ),
                failed_then_passed=sum(
                    bool(q["failures"]) and not v["failures"]
                    for q, v in zip(panel, final, strict=True)
                ),
            )
        out[name] = results
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=2)
    p.add_argument(
        "--exact",
        action="store_true",
        help="Require every three-turn result to match the original platform byte for byte",
    )
    p.add_argument("--report", type=Path, help="Write a new file or require it to equal the result")
    args = p.parse_args()
    folder = commission.ROOT
    commission.check(folder, external=commission.REPORT)
    spec = study.read(folder / "recipe.json")
    seal = study.read(folder / "sealed.json")
    rows = {
        (r["setup"], r["mode"], r["code"]): r
        for r in pq.read_table(folder / "commission_motion-test.parquet").to_pylist()
    }
    jobs = [
        (spec, i, name, codes[i], rows, args.exact)
        for i in range(64)
        for name, codes in (
            ("control", [spec["plan"]["control"]] * 64),
            ("recommended", seal["predictions"]["recommended"]),
        )
    ]
    records = []
    with ThreadPoolExecutor(args.workers) as pool:
        for item in pool.map(replay, jobs):
            records.append(item)
            if len(records) % 16 == 0:
                print(len(records), "of", len(jobs), flush=True)
    report = dict(
        version="commission-timing-v1",
        source=digest(folder / "manifest.json"),
        dt_ps=spec["plan"]["conditions"]["dt_ps"],
        pitch_ps=spec["plan"]["conditions"]["pitch_ps"],
        matched_hashes=sum(r["exact"] for r in records),
        runs=len(records),
        summary=summarize(records),
        records=records,
    )
    print(report["matched_hashes"], "exact matches")
    print(report["summary"])
    if args.report:
        tournament.save(args.report, report)


if __name__ == "__main__":
    main()
