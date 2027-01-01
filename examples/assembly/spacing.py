"""Check every interval of a recorded prepared-gear launch using Python alone."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from itertools import product
from pathlib import Path

PIN = "cbd08b8e801980118a49ad8974c5743329ef5be6f070e8ce3b17026815dccf01"
SCORES = Path(__file__).resolve().parents[2] / "reports/shaft-spacing.json"
DRAWINGS = ("both-34-042", "ring-94")
DIRECTIONS = ("cold_forward", "cold_reverse")
ALIGNMENTS = ("nominal", "nominal-minus", "nominal-plus")
STEPS = ("5fs", "1.25fs")


def intervals(path=SCORES):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Use the published shaft-spacing scores")
    score = json.loads(raw)
    packed = path.with_suffix(".json.gz").read_bytes()
    if hashlib.sha256(packed).hexdigest() != score["archive"]:
        raise ValueError("Changed archive")
    expected = set(product(DRAWINGS, range(16), STEPS, DIRECTIONS))
    for group in json.loads(gzip.decompress(packed))["records"]:
        gear, i, prep, distance, step, direction = group["key"]
        key = (gear, i, step, direction)
        if (
            key not in expected
            or prep != "prepared"
            or distance != 79.5
            or set(group["rows"]) != set(ALIGNMENTS)
        ):
            raise ValueError("Unexpected launch or setting")
        expected.remove(key)
        for setting in ALIGNMENTS:
            windows = group["rows"][setting]["intervals"]
            if len(windows) != 3:
                raise ValueError("Missing interval")
            for j, record in enumerate(windows, 1):
                r = record["result"]
                if r["elapsed_ps"] != 672 or r["status"] != "completed":
                    raise ValueError("Expected a full trajectory in this archive")
                yield dict(
                    drawing=gear,
                    position=i,
                    direction=direction,
                    setting=setting,
                    step=step,
                    interval=j,
                    peak_nN=r["peak_reaction_nn"],
                    phase_teeth=r["peak_phase_teeth"],
                    clearance_ratio=r["min_r_over_sigma"],
                    late_speed_ratio=r["late_throughput"],
                    work_eV=r["load_work_ev"],
                    faults=" ".join(r["failures"]),
                )
    if expected:
        raise ValueError("Missing launches")


def limits(row):
    """Use the four observed motion limits. The complete study also accounts for setup."""
    for k in ("late_speed_ratio", "peak_nN", "clearance_ratio", "phase_teeth"):
        if not math.isfinite(row[k]):
            raise ValueError(f"Nonfinite {k}")
    reasons = []
    if row["late_speed_ratio"] < 0.9 or row["late_speed_ratio"] > 1.1:
        reasons.append("settled")
    if row["peak_nN"] > 8:
        reasons.append("support")
    if row["clearance_ratio"] < 0.68:
        reasons.append("clearance")
    if row["phase_teeth"] > 0.30:
        reasons.append("phase")
    if set(reasons) != set(row["faults"].split()):
        raise ValueError("The four measured limits cannot reproduce this failure list")
    return reasons


def paired(rows):
    bad = {}
    for row in rows:
        reasons = limits(row)
        if row["drawing"] != DRAWINGS[0] or row["setting"] != "nominal" or row["position"] % 2 == 0:
            continue
        start = (row["position"], row["direction"])
        sample = (row["step"], row["interval"])
        entry = bad.setdefault(start, {})
        if sample in entry:
            raise ValueError("Repeated sample")
        entry[sample] = set(reasons)
    if set(bad) != set(product(range(1, 16, 2), DIRECTIONS)) or any(
        set(v) != set(product(STEPS, (1, 2, 3))) for v in bad.values()
    ):
        raise ValueError("Incomplete paired test")
    for step in (*STEPS, "either"):
        keep = [step] if step in STEPS else STEPS
        series = [{(s, t): v for (s, t), v in trial.items() if s in keep} for trial in bad.values()]
        combined = [set.union(*labeled.values()) for labeled in series]
        counts = Counter(k for v in combined for k in v)
        first = sum(not any(v for (_, i), v in q.items() if i == 1) for q in series)
        yield dict(
            step=step,
            starts=len(bad),
            first_clear=first,
            all_clear=combined.count(set()),
            **{k: counts[k] for k in ("settled", "support", "clearance", "phase")},
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--all",
        action="store_true",
        help="Emit all 1,152 intervals instead of the paired held-out summary",
    )
    args = cli.parse_args()
    rows = list(intervals())
    summary = list(paired(rows))
    data = rows if args.all else summary
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)


if __name__ == "__main__":
    main()
