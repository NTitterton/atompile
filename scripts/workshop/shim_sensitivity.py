"""Which physical checks change between two integrations of the same Shims launches?"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from atompile import guide, shim_game, tables
from atompile.fetch import digest
from atompile.snapshot import Snapshot

# Compare distinct machines. Duplicate letters that share a trajectory count once.
PANELS = {
    "training": ("train", "resolution", range(4, 132), 6096, 0.020, 0.005),
    "deployment": ("test", "refine", range(32), 1536, 0.005, 0.0025),
}
INPUTS = (
    "driver_start",
    "clock",
    "cold",
    "span_angstrom",
    "axial_angstrom",
    "scale",
    "pitch_ps",
    "load_pn_nm",
    "pitches",
    "initial_phase_teeth",
)
FIELDS = ("min_r_over_sigma", "peak_phase_teeth", "peak_reaction_nn", "load_work_ev")
MOTORS = ("throughput", "late_throughput")
COLUMNS = (
    "id",
    "candidate",
    "drive",
    "case",
    "status",
    "admissible",
    "failures",
    "dt_ps",
    "requested_steps",
    *INPUTS,
    *FIELDS,
    *MOTORS,
)


def grid(row, limit):
    """Check the requested grid even after a start stops early."""
    pitch = row["pitch_ps"]
    if not math.isfinite(pitch) or pitch <= 0:
        return False
    duration = pitch * 16
    if row["drive"] == "speed":
        duration += 0.5 * pitch if row["cold"] else 0.0
        steps = math.ceil(duration / limit)
    else:
        steps = 2 * math.ceil(0.5 * duration / limit)
    return row["requested_steps"] == steps and row["dt_ps"] == duration / steps


def index(records, panel, sites, limit):
    chosen = {}
    for row in records:
        group, token = row["id"].split(".")
        if group != panel or int(token) not in sites:
            continue
        site = int(token)
        j = row["candidate"]
        drive = row["drive"]
        case = row["case"]
        key = site, j, drive, case
        if (
            key in chosen
            or row["id"] != f"{panel}.{site:04}"
            or type(j) is not int
            or j not in range(6)
            or drive not in shim_game.STARTS
            or case not in shim_game.CASES
            or row["cold"] != case.startswith("cold")
            or (row["load_pn_nm"] < 0) != case.endswith("reverse")
            or row["pitches"] != 16
            or not grid(row, limit)
            or row["admissible"] != (not row["failures"])
            or row["admissible"]
            and row["status"] != "completed"
            or len(set(row["failures"])) != len(row["failures"])
        ):
            raise ValueError("Invalid or duplicate launch")
        chosen[key] = row
    for site in sites:
        candidates = {j for i, j, _, _ in chosen if i == site}
        if candidates not in (set(range(3)), set(range(6))) or any(
            (site, j, m, c) not in chosen
            for j in candidates
            for m in shim_game.STARTS
            for c in shim_game.CASES
        ):
            raise ValueError("Incomplete machine or missing launch")
    return chosen


def analyze(pairs, drive):
    outcomes = Counter()
    failure = Counter()
    alone = Counter()
    on_grid = Counter()
    starts = Counter()
    diffs = {k: [] for k in FIELDS + (MOTORS if drive == "torque" else ())}
    for a, b in pairs:
        if any(a[k] != b[k] for k in INPUTS):
            raise ValueError("Changed installation, load or initial phase")
        state = (a["admissible"], b["admissible"])
        outcomes[state] += 1
        if state[0] == state[1]:
            continue
        failed = b if state[0] else a
        starts[a["case"]] += 1
        failure.update(failed["failures"])
        if len(failed["failures"]) == 1:
            alone.update(failed["failures"])
        on_grid[failed["status"]] += 1
        if failed["status"] == "completed":
            for k, values in diffs.items():
                if not np.isfinite([a[k], b[k]]).all():
                    raise ValueError("Invalid endpoint")
                values.append(abs(b[k] - a[k]))
    return dict(
        starts=sum(outcomes.values()),
        both=outcomes[True, True],
        neither=outcomes[False, False],
        lost=outcomes[True, False],
        gained=outcomes[False, True],
        changed=sum(starts.values()),
        by_start=dict(starts),
        failed_status=dict(on_grid),
        any_failure=dict(failure),
        only_failure=dict(alone),
        completed_abs_change={
            k: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)))
            for k, v in diffs.items()
            if v
        },
    )


def compare(left, right, group):
    before, after, sites, total, lo, hi = PANELS[group]
    a = index(left, before, sites, lo)
    b = index(right, after, sites, hi)
    if len(a) != total or a.keys() != b.keys():
        raise ValueError("Different machines or repeat schedule")
    return {
        drive: analyze(((a[k], b[k]) for k in a if k[2] == drive), drive)
        for drive in shim_game.STARTS
    }


def read(db, split):
    for batch in db.batches("measurements", split, columns=list(COLUMNS)):
        yield from batch.to_pylist()


def report(db):
    deployment = list(read(db, "test"))
    return dict(
        dataset=db.sha256,
        script=digest(Path(__file__)),
        training=compare(read(db, "train"), read(db, "resolution"), "training"),
        deployment=compare(deployment, deployment, "deployment"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=tables.DEFAULT, help="Parent of the Shims directory"
    )
    p.add_argument(
        "--download", action="store_true", help="Fetch up to 50 MB of measurement tables"
    )
    p.add_argument("--sha256", help="Manifest digest for a full local release")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path)
    output.add_argument("--verify", type=Path)
    args = p.parse_args()
    known = guide.read()["editions"].get("shims", {}).get("manifest")
    if args.download:
        if args.sha256 and args.sha256 != known:
            p.error("Use the public manifest when downloading")
        tables.obtain(
            "shims",
            tables=[("measurements", s) for s in ("train", "resolution", "test")],
            out=args.root,
            limit_mb=50,
        )
    if not (args.sha256 or known):
        p.error("Use a pinned manifest or a guide containing Shims")
    summary = report(Snapshot(args.root / "shims", sha256=args.sha256 or known))
    if args.verify and json.loads(args.verify.read_bytes()) != summary:
        raise ValueError("Different paired measurements or failure breakdown")
    text = json.dumps(summary, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
