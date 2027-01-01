"""Follow one prepared start as the motor control and timestep change.

Read only the two published archives with the same fixed 79.5 angstrom nominal
setting. Keep the 5 fs and 1.25 fs attempts paired. No simulator or NumPy.
"""

from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[2] / "reports"
FEEDBACK = "da6b1ce565ff227ec6d089402232754300cbc53ecf2da7532ed3e34d69496183"
CONSTANT = "cbd08b8e801980118a49ad8974c5743329ef5be6f070e8ce3b17026815dccf01"
WHEELS = ("both-34-042", "ring-94")
DIRECTIONS = ("cold_forward", "cold_reverse")
STEPS = ("5fs", "1.25fs")
METHODS = ("constant", "every12", "live", "clock12")
LIMITS = ("settled", "support", "clearance", "phase", "throughput")


def read(root, stem, pin):
    raw = (root / (stem + ".json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Different score report")
    data = json.loads(raw)
    packed = (root / (stem + ".json.gz")).read_bytes()
    if hashlib.sha256(packed).hexdigest() != data["archive"]:
        raise ValueError("Different observation archive")
    return data, json.loads(gzip.decompress(packed))["records"]


def failures(r):
    """Reconstruct all observed faults at this setting before matching starts."""
    if (
        r["status"] != "completed"
        or r["elapsed_ps"] != 672
        or not all(
            math.isfinite(r[k])
            for k in (
                "late_throughput",
                "peak_reaction_nn",
                "min_r_over_sigma",
                "peak_phase_teeth",
                "throughput",
            )
        )
    ):
        raise ValueError("Expected a complete finite window")
    ok = dict(
        settled=0.9 <= r["late_throughput"] <= 1.1,
        support=r["peak_reaction_nn"] <= 8,
        clearance=r["min_r_over_sigma"] >= 0.68,
        phase=r["peak_phase_teeth"] <= 0.30,
        throughput=0.8 <= r["throughput"] <= 1.2,
    )
    missed = [k for k, yes in ok.items() if not yes]
    if sorted(missed) != sorted(r["failures"]) or r["admissible"] != (not missed):
        raise ValueError("Need additional limits for this trajectory")
    return missed


def launches(root=ROOT):
    """Hold gear, release, direction and numerical step fixed for each comparison."""
    report, feedback = read(root, "prepared-feedback", FEEDBACK)
    _, fixed = read(root, "shaft-spacing", CONSTANT)
    if report["reference"] != CONSTANT or report["choice"] != {
        "setting": "nominal",
        "span_A": 79.5,
    }:
        raise ValueError("Different preparation or mounting")
    inputs = {}
    for row in fixed:
        name, i, prep, span, h, d = row["key"]
        key = (name, i, h, d)
        if key in inputs or prep != "prepared" or span != 79.5:
            raise ValueError("Wrong constant drive")
        inputs[key] = row["rows"]["nominal"]
    expected = set(product(WHEELS, range(16), STEPS, DIRECTIONS))
    if set(inputs) != expected:
        raise ValueError("Missing starts")
    for row in feedback:
        key = tuple(row["key"])
        if key not in expected:
            raise ValueError("Different or repeated feedback start")
        expected.remove(key)
        baseline = inputs[key]
        for tag in METHODS:
            run = baseline if tag == "constant" else row["rows"]["chosen." + tag]
            if run["initial"] != baseline["initial"]:
                raise ValueError("Different start for comparison")
            windows = run["intervals"] if tag == "constant" else [run["startup"], *run["later"]]
            if len(windows) != 3:
                raise ValueError("Expected three intervals")
            yield (*key, tag), [w["result"] for w in windows]
    if expected:
        raise ValueError("Incomplete feedback panel")


def records(root=ROOT):
    for (name, i, h, d, method), windows in launches(root):
        clear = True
        for n, r in enumerate(windows, 1):
            faults = failures(r)
            clear = clear and not faults
            yield dict(
                drawing=name,
                position=i,
                direction=d,
                command=method,
                step=h,
                interval=n,
                late_speed_ratio=r["late_throughput"],
                mean_speed_ratio=r["throughput"],
                peak_nN=r["peak_reaction_nn"],
                clearance_ratio=r["min_r_over_sigma"],
                phase_teeth=r["peak_phase_teeth"],
                faults=" ".join(faults),
                clear_so_far=int(clear),
            )


def summary(rows):
    masks = {}
    for row in rows:
        if row["drawing"] != WHEELS[0] or not row["position"] % 2:
            continue
        k = (row["command"], row["position"], row["direction"], row["step"], row["interval"])
        if k in masks:
            raise ValueError("Duplicate interval")
        masks[k] = set(row["faults"].split())
    starts = list(product(range(1, 16, 2), DIRECTIONS))
    if set(masks) != set(product(METHODS, range(1, 16, 2), DIRECTIONS, STEPS, (1, 2, 3))):
        raise ValueError("Need every signed start at both steps")
    for method in METHODS:
        first = both = 0
        flags = Counter()
        for i, d in starts:
            first += not any(masks[method, i, d, h, 1] for h in STEPS)
            observed = set().union(*(masks[method, i, d, h, n] for h in STEPS for n in (1, 2, 3)))
            both += not observed
            flags.update(observed)
        yield dict(
            command=method,
            starts=len(starts),
            first_clear=first,
            all_clear=both,
            **{k: flags[k] for k in LIMITS},
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--position", type=int, choices=range(16))
    p.add_argument("--direction", choices=("forward", "reverse"), default="forward")
    p.add_argument("--wheel", choices=WHEELS, default=WHEELS[0])
    args = p.parse_args()
    rows = list(records())
    result = list(summary(rows))
    if args.all:
        result = rows
    elif args.position is not None:
        result = [
            r
            for r in rows
            if r["position"] == args.position
            and r["drawing"] == args.wheel
            and r["direction"] == "cold_" + args.direction
        ]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
    main()
