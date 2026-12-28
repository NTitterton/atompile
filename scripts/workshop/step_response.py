"""Do finer integrations agree on work, force and speed in Mounting Repeats?"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from atompile import drive_choices, guide, tables
from atompile import mounting_check as check
from atompile import mounting_labels as labels
from atompile import shim_game as game
from atompile import shim_results as pairs
from atompile.fetch import digest
from atompile.snapshot import Snapshot

GRID = {
    "train": (16, 0.02),
    "resolution": (16, 0.005),
    "half": (16, 0.0025),
    "quarter": (16, 0.00125),
    "long": (48, 0.005),
    "deep": (48, 0.00125),
}
BOTH = ("load_work_ev", "peak_reaction_nn", "min_r_over_sigma", "peak_phase_teeth")
FIELDS = {"speed": BOTH, "torque": (*BOTH, "throughput", "late_throughput")}


def physical_inputs(row, candidate, drive, case):
    """Recover a start from the game without consulting any simulation outputs."""
    start, dx, dz, pitch, load, scale = drive_choices.condition(
        row["installation"], game.settings()
    )
    b = row["machines"][candidate]
    pitches, limit = GRID[row["stage"]]
    cold = case.startswith("cold")
    duration = pitch * pitches
    if drive == "speed":
        duration += 0.5 * pitch if cold else 0.0
        n = math.ceil(duration / limit)
    else:
        n = 2 * math.ceil(0.5 * duration / limit)
    return dict(
        driver_start=start,
        clock=(b["clock"] - start) % 16,
        cold=cold,
        span_angstrom=b["span"] + dx,
        axial_angstrom=b["axial"] + dz,
        pitch_ps=pitch,
        load_pn_nm=-load if case.endswith("reverse") else load,
        scale=scale,
        pitches=pitches,
        requested_steps=n,
        dt_ps=duration / n,
    )


def inspect(row, trial):
    drive = trial["drive"]
    case = trial["case"]
    j = trial["candidate"]
    code = 4 * game.STARTS.index(drive) + game.CASES.index(case)
    fields = physical_inputs(row, j, drive, case)
    if any(trial[k] != v for k, v in fields.items()):
        raise ValueError("Different installation, mounting or grid")
    end = trial["steps"]
    passed = trial["admissible"]
    failed = trial["failures"]
    done = trial["status"] == "completed"
    if (
        trial["status"] not in {"unseated", "slipped", "collision", "completed"}
        or type(end) is not int
        or not 0 <= end <= fields["requested_steps"]
        or done
        and end != fields["requested_steps"]
        or passed != bool(row["passed"][row["candidate"].index(j)][code])
        or passed != (not failed)
        or passed
        and not done
        or len(failed) != len(set(failed))
    ):
        raise ValueError("Invalid endpoint or action result")
    if trial["status"] == "unseated":
        if end or trial["initial_phase_teeth"] is not None or failed != ["unseated"]:
            raise ValueError("Unseated machine moved")
    elif trial["initial_phase_teeth"] is None or not math.isfinite(trial["initial_phase_teeth"]):
        raise ValueError("Invalid starting phase")
    if done:
        if any(trial[k] is None or not math.isfinite(trial[k]) for k in FIELDS[drive]):
            raise ValueError("Missing endpoint")
        limits = dict(
            support=trial["peak_reaction_nn"] > game.settings()["duty"]["support"],
            clearance=trial["min_r_over_sigma"] < 0.68,
            phase=trial["peak_phase_teeth"] > 0.30,
        )
        if drive == "torque":
            limits["settled"] = not in_band(trial["late_throughput"])
            limits["throughput"] = not 0.8 <= trial["throughput"] <= 1.2
        if any((k in failed) != bad for k, bad in limits.items()):
            raise ValueError("Continuous measurement disagrees with failed check")


def index(groups, records):
    """Key by physical machine, never by the number of available action names."""
    expected = {
        (r["id"], j, drive, case): (name, i, r)
        for name, sites in groups.items()
        for i, r in sites.items()
        for j in set(r["candidate"])
        for drive in game.STARTS
        for case in game.CASES
    }
    found = {name: {} for name in groups}
    phase = {}
    for r in records:
        key = r["id"], r["candidate"], r["drive"], r["case"]
        if type(r["candidate"]) is not int or key not in expected:
            raise ValueError("Unexpected or duplicate measurement")
        name, i, row = expected.pop(key)
        inspect(row, r)
        item = (i, *key[1:])
        if phase.setdefault(item, r["initial_phase_teeth"]) != r["initial_phase_teeth"]:
            raise ValueError("Starting phase changed")
        found[name][item] = r
    if expected:
        raise ValueError("Missing physical start")
    return found


def in_band(speed):
    return 0.9 <= speed <= 1.1


def spread(values):
    """Preserve direction alongside distances. Each entry represents one physical start."""
    if not values:
        return None
    v = np.asarray(values, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("Invalid difference")
    q = np.percentile(np.abs(v), [50, 90, 99, 100])
    return dict(
        n=len(v),
        mean=float(v.mean()),
        median_abs=float(q[0]),
        p90_abs=float(q[1]),
        p99_abs=float(q[2]),
        max_abs=float(q[3]),
    )


def differences(items, drive):
    """All pairs, including failures, with endpoint comparisons only at full duration."""
    complete = [(a, b) for a, b in items if a["status"] == b["status"] == "completed"]
    flipped = [(a, b) for a, b in complete if a["admissible"] != b["admissible"]]
    changes = sum(a["admissible"] != b["admissible"] for a, b in items)

    def summarize(rows):
        return {f: spread([b[f] - a[f] for a, b in rows]) for f in FIELDS[drive]}

    return dict(
        starts=len(items),
        both_completed=len(complete),
        both_passed=sum(a["admissible"] and b["admissible"] for a, b in items),
        changes=changes,
        changes_incomplete=changes - len(flipped),
        failures_on_change=dict(
            Counter(
                s
                for a, b in items
                if a["admissible"] != b["admissible"]
                for s in (a if not a["admissible"] else b)["failures"]
            )
        ),
        completed=summarize(complete),
        completed_and_changed=summarize(flipped),
    )


def refinement(rows, drive):
    """Compare adjacent step changes on exactly the same set of full-duration launches."""
    a, b, c = (rows[name] for name in labels.SHORT)
    triples = [(a[k], b[k], c[k]) for k in sorted(a) if k[2] == drive]
    complete = [t for t in triples if all(r["status"] == "completed" for r in t)]
    result = {}
    for key in FIELDS[drive]:
        first = [y[key] - x[key] for x, y, _ in complete]
        last = [z[key] - y[key] for _, y, z in complete]
        result[key] = dict(
            first=spread(first),
            last=spread(last),
            smaller=sum(abs(v) < abs(u) for u, v in zip(first, last, strict=True)),
            equal=sum(abs(v) == abs(u) for u, v in zip(first, last, strict=True)),
        )
    verdicts = Counter("".join(str(int(r["admissible"])) for r in t) for t in triples)
    return dict(
        starts=len(triples), completed=len(complete), pass_sequences=dict(verdicts), fields=result
    )


def window_check(row, obs):
    if any(row[k] != obs[k] for k in ("status", "requested_steps", "steps")):
        raise ValueError("Misaligned observation window")
    if row["status"] == "unseated":
        return
    # S8 and H16 have a 1/2 ratio and turn in opposite directions.
    nominal = -0.5 * row["target_driver_rad_ps"] * row["pitch_ps"]
    a, b, c, d = obs["angles"]
    for name, value in (
        ("early", None if b is None else (b - a) / (8 * nominal)),
        ("late", None if d is None else (d - c) / (24 * nominal)),
    ):
        if obs[name] != value:
            raise ValueError("Window speed does not follow the signed angular motion")
    if row["status"] == "completed" and not math.isclose(
        row["late_throughput"], obs["late"], rel_tol=1e-11, abs_tol=1e-11
    ):
        raise ValueError("Different late speeds")
    if any((obs["first_" + k] is not None) != (k in row["failures"]) for k in check.EVENTS):
        raise ValueError("Crossing does not match the stored result")


def prefix(short, long, windows):
    """Compare the same early speed interval in two independent integrations."""
    buckets = {"same_step": [], "roundoff": [], "different_count": []}
    for key, b in sorted(long.items()):
        _, j, drive, case = key
        if drive != "torque":
            continue
        a = short[key]
        obs = windows[b["id"], j, case]
        window_check(b, obs)
        count_gap = 3 * a["requested_steps"] - b["requested_steps"]
        if count_gap not in (0, 2, 4):
            raise ValueError("Cannot match the integration limits")
        which = (
            "different_count"
            if count_gap
            else ("same_step" if a["dt_ps"] == b["dt_ps"] else "roundoff")
        )
        buckets[which].append((a, b, obs))

    def summary(items):
        gaps = []
        crossed = Counter()
        band = 0
        for a, b, w in items:
            if a["status"] != "completed" or w["early"] is None:
                continue
            gaps.append(w["early"] - a["late_throughput"])
            band += in_band(w["early"]) != in_band(a["late_throughput"])
            for k in check.EVENTS:
                first = w["first_" + k]
                if (k in a["failures"]) != (
                    first is not None and 3 * first <= b["requested_steps"]
                ):
                    crossed[k] += 1
        return dict(
            starts=len(items),
            comparable=len(gaps),
            speed=spread(gaps),
            over_1e_10=sum(abs(x) > 1e-10 for x in gaps),
            changed_speed_band=band,
            changed_crossing={k: crossed[k] for k in check.EVENTS},
            relative_step=spread([b["dt_ps"] / a["dt_ps"] - 1 for a, b, _ in items]),
        )

    return {k: summary(v) for k, v in buckets.items()}


def report(db):
    groups = labels.organize(pairs.rows(db, "games", "train"))
    windows = check.check_windows(pairs.rows(db, "windows", "train"), groups)
    rows = index(groups, pairs.rows(db, "measurements", "train"))
    if sum(map(len, rows.values())) != 30432:
        raise ValueError("Unexpected number of measurements")
    matched = {}
    # Include the original training diagnostic for comparison with the finer grids.
    for early, late in (("train", "resolution"), *labels.CONTRASTS):
        if GRID[early][0] != GRID[late][0]:
            continue
        a, b = rows[early], rows[late]
        if a.keys() != b.keys():
            raise ValueError("Different set of installations")
        matched[early + "-" + late] = {
            drive: differences([(a[k], b[k]) for k in sorted(a) if k[2] == drive], drive)
            for drive in game.STARTS
        }
    return dict(
        dataset=db.sha256,
        script=digest(Path(__file__)),
        matched=matched,
        refinement={d: refinement(rows, d) for d in game.STARTS},
        same_interval={
            short + "-" + long: prefix(rows[short], rows[long], windows)
            for short, long in (("resolution", "long"), ("quarter", "deep"))
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=tables.DEFAULT, help="Parent of mounting-repeats"
    )
    parser.add_argument("--download", action="store_true", help="Fetch the three training tables")
    parser.add_argument("--sha256", help="Trusted manifest of a full local edition")
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--out", type=Path)
    dest.add_argument("--verify", type=Path)
    args = parser.parse_args()
    known = guide.read()["editions"].get(check.NAME, {}).get("manifest")
    if not (args.sha256 or known):
        parser.error("Use a pinned manifest or a guide containing Mounting Repeats")
    if args.download:
        if not known or args.sha256 and args.sha256 != known:
            parser.error("Use the public edition when downloading")
        tables.obtain(
            check.NAME,
            tables=[(k, "train") for k in ("games", "measurements", "windows")],
            out=args.root,
            limit_mb=50,
        )
    summary = report(Snapshot(args.root / check.NAME, sha256=args.sha256 or known))
    if args.verify and json.loads(args.verify.read_bytes()) != summary:
        raise ValueError("Different measurements or step comparisons")
    text = json.dumps(summary, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
