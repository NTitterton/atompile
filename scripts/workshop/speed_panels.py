"""Separate brake work at the mean output rate from work due to variation.

Use the two public Fixed Gears tables. No new model call or integration is needed.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import joint, joint_archive
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import archive, evaluation, game, results, speed
from nanollm.workshop import permanent

REPORT = Path("reports/fixed-speed.json")
BASIS = Path("reports/permanent.json")
PAIRS = (
    ("trained", "original"),
    ("trained_adjusted", "original_adjusted"),
    ("trained_adjusted", "rule_adjusted"),
)
ENERGIES = (
    "supply_ev",
    "load_ev",
    "steady_ev",
    "variation_ev",
    "returned_ev",
    "stored_ev",
    "residual_ev",
)
FIELDS = (*ENERGIES, "relative_rms")
SPLITS = {"both": slice(None), "warm": slice(0, 2), "cold": slice(2, 4)}


def table(db, key, cols):
    out = {}
    for batch in db.batches(key, "test"):
        for r in batch.to_pylist():
            idx = tuple(r[k] for k in cols)
            if idx in out:
                raise ValueError("Duplicate installation or launch")
            out[idx] = r
    return out


def recover(stage, book, choices, trials):
    """Join by physical candidate, including roles that share an entire trajectory."""
    spec, builds, installs = permanent.panel(stage, book)
    mode = game.settings()[permanent.mode(stage)]
    labels = [[k for k, v in spec["groups"].items() if j in v] for j in range(len(builds))]
    values = {k: [] for k in spec["groups"]}
    for i, stress in enumerate(installs):
        session = f"{stage}.{i:04}"
        for j, b in enumerate(builds):
            row = choices.pop((session, j))
            if (
                row["index"] != i
                or row["build"] != asdict(b)
                or row["installation"] != asdict(stress)
                or row["labels"] != labels[j]
            ):
                raise ValueError("Unmatched selected machine")
            flat = [trials.pop((session, j, case)) for case in archive.CASES]
            group = [joint_archive.measure(m) for m in flat]
            if list(archive.launches(session, j, b, stress, group, mode)) != flat:
                raise ValueError("Launch conditions differ from nominal request")
            metrics = game.report(group)
            if any(row[k] != metrics[src] for k, src in (("passed", "passed"), ("score", "grade"))):
                raise ValueError("Changed original score")
            rotor = joint.pair((b.driver, b.follower)).follower
            arms = [speed.breakdown(r, rotor) if r["admissible"] else None for r in group]
            for k in labels[j]:
                values[k].append(arms)
    return values


def totals(rows, keep):
    """One row per installation, preserving all four launches for paired resampling."""
    n = len(rows)
    if keep.shape != (n, 4) or keep.dtype != np.bool_:
        raise ValueError("Expected one mask per start")
    fields = np.zeros((n, len(FIELDS) + 1))
    for i, line in enumerate(rows):
        if len(line) != 4:
            raise ValueError("Missing starts")
        for j, w in enumerate(line):
            if keep[i, j]:
                if w is None:
                    raise ValueError("A failed start cannot count as delivered work")
                fields[i, :-1] += [getattr(w, k) for k in FIELDS]
                fields[i, -1] += 1
    return fields


def weights(n, config):
    take = results.draw(n, config)
    bins = take + np.arange(len(take))[:, None] * n
    return np.bincount(bins.ravel(), minlength=n * len(take)).reshape(len(take), n).astype(float)


def compare(a, b, boots, percentiles, scope):
    masks = [np.array([[v is not None for v in line] for line in rows], bool) for rows in (a, b)]
    shared = masks[0] & masks[1]
    include = np.zeros_like(shared)
    include[:, SPLITS[scope]] = True
    shared &= include
    count = int(shared.sum())
    masks = [mask & include for mask in masks]
    info = dict(
        launches=int(include.sum()),
        shared=count,
        installations=len(shared),
        contributing=int(shared.any(1).sum()),
        passed=[int(m.sum()) for m in masks],
    )
    if not count:
        return dict(**info, estimates=None)
    x, y = [totals(rows, shared) for rows in (a, b)]
    if not np.array_equal(x[:, -1], y[:, -1]):
        raise ValueError("Unpaired starts")

    def measures(group):
        # First row is the observed sample. Discard only wholly empty resamples.
        v = np.vstack([group.sum(0), boots @ group])
        m = dict(zip((*FIELDS, "count"), v[v[:, -1] > 0].T, strict=True))
        estimates = {k: m[k] / m["count"] for k in FIELDS}
        estimates.update(
            brake_fraction=m["load_ev"] / m["supply_ev"],
            steady_fraction=m["steady_ev"] / m["supply_ev"],
        )
        return estimates

    left, right = measures(x), measures(y)
    data = {}
    for k, values in left.items():
        d = values - right[k]
        data[k] = dict(
            left=float(values[0]),
            right=float(right[k][0]),
            delta=float(d[0]),
            interval=np.percentile(d[1:], percentiles).tolist() if len(d) > 1 else None,
        )
    return dict(**info, replicates=len(left["load_ev"]) - 1, estimates=data)


def summarize(db):
    earlier = json.loads(BASIS.read_bytes())
    book = permanent.locked(permanent.SEAL, earlier["selection"])
    cfg = permanent.settings()["analysis"]
    choices = table(db, "panels", ["id", "candidate"])
    trials = table(db, "measurements", ["id", "candidate", "case"])
    panels = {}
    for stage in permanent.PANELS:
        rows = recover(stage, book, choices, trials)
        boots = weights(len(rows["trained"]), cfg)
        comparisons = {}
        for left, right in PAIRS:
            key = f"{left}-{right}"
            parts = {
                name: compare(rows[left], rows[right], boots, cfg["percentiles"], name)
                for name in SPLITS
            }
            ref = earlier["panels"][stage]["paired"][key]["common"]
            both = parts["both"]
            n = both["shared"]
            if n != ref["observations"] or n != parts["cold"]["shared"] + parts["warm"]["shared"]:
                raise ValueError("Common success counts do not match")
            if n:
                obs = both["estimates"]
                for k in ("left", "right"):
                    for metric, src in (("supply_ev", "supply_ev"), ("load_ev", "work_ev")):
                        compare_lock(ref[k][src], obs[metric][k] * n)
                    compare_lock(ref[k]["fraction"], obs["brake_fraction"][k])
            comparisons[key] = parts
        panels[stage] = comparisons
    if choices or trials:
        raise ValueError("Unallocated test rows")
    return dict(
        dataset=db.sha256,
        basis=digest(BASIS),
        analysis=digest(Path(__file__)),
        method=digest(Path(speed.__file__)),
        panels=panels,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("artifacts/experiments"))
    cli.add_argument("--sha256")
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    name = "fixed-gears"
    pin = (
        a.sha256
        or json.loads(Path("reports/experiments.json").read_bytes())["snapshots"][name]["sha256"]
    )
    db = Snapshot(a.root / name, sha256=pin)
    report = summarize(db)
    evaluation.publish(REPORT, report, verify_only=a.verify)
    estimates = report["panels"]["test"]["trained-original"]["both"]["estimates"]
    print(estimates and estimates["steady_fraction"])


if __name__ == "__main__":
    main()
