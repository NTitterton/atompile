"""Measure delivered work, supply and their ratio on paired Rebuild successes.

Read the three public test tables, including the hold and both changes in
fidelity. Keep every seed, direction and initial speed with its installation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from atompile import guide, tables
from atompile import rebuild_results as scores
from atompile.fetch import digest
from atompile.snapshot import Snapshot

if __package__:
    from . import shim_work
else:
    import shim_work


GRID = {
    "screen": (16, 0.02),
    "test": (16, 0.005),
    "refine": (16, 0.00125),
    "endurance": (48, 0.005),
}
COLUMNS = (*shim_work.COLUMNS, "pitches", "dt_ps", "requested_steps", "steps", "status", "failures")
REFERENCES = ("supervised", "direct", "base", "draft", "always_a", "fixed", "neighbors", "feedback")


def grid(trial, stage):
    pitches, limit = GRID[stage]
    period = trial["pitch_ps"]
    duration = period * pitches
    if trial["drive"] == "speed":
        duration += 0.5 * period if trial["cold"] else 0.0
        n = math.ceil(duration / limit)
    elif trial["drive"] == "torque":
        n = 2 * math.ceil(0.5 * duration / limit)
    else:
        raise ValueError("Wrong drive")
    steps = trial["steps"]
    completed = trial["status"] == "completed"
    if (
        trial["pitches"] != pitches
        or trial["requested_steps"] != n
        or trial["dt_ps"] != duration / n
        or type(steps) is not int
        or not 0 <= steps <= n
        or (completed and steps != n)
        or trial["status"] not in ("completed", "unseated", "slipped", "collision")
        or (trial["status"] == "unseated" and steps != 0)
        or (trial["admissible"] and not completed)
        or trial["admissible"] != (not trial["failures"])
    ):
        raise ValueError("Inconsistent time grid or launch")


def recover(panels, records):
    targets = {r["id"]: r for group in panels.values() for r in group}

    def checked():
        for rec in records:
            if rec["id"] not in targets:
                raise ValueError("Unexpected deployment")
            grid(rec, targets[rec["id"]]["stage"])
            yield rec

    return shim_work.recover(targets, checked())


def select(rows, indices, measurements, drive):
    if indices.ndim != 2 or len(rows) > indices.shape[1] or indices.min() < 0 or indices.max() > 6:
        raise ValueError("Wrong retained machines")
    chosen = [
        [measurements[row["id"], row["candidate"][k]][drive] for k in indices[:, i]]
        for i, row in enumerate(rows)
    ]
    ok, _, work, supply = np.moveaxis(np.asarray(chosen), -1, 0)
    return ok.astype(bool), work, supply


def weights(samples):
    n = samples.shape[1]
    out = np.zeros(samples.shape, dtype=float)
    for row, draw in zip(out, samples, strict=True):
        row[:] = np.bincount(draw, minlength=n)
    return out


def shared(a, b, boot):
    """Ratio of sums, with an interval on change in brake work per shared pass too."""
    common = a[0] & b[0]
    counts = common.sum((1, 2))
    out = dict(
        installations=len(common),
        slots=int(common.size),
        left_passes=a[0].sum((0, 2)).tolist(),
        right_passes=b[0].sum((0, 2)).tolist(),
        common_by_seed=common.sum((0, 2)).tolist(),
        common=int(counts.sum()),
        sites=int((counts > 0).sum()),
        energy=None,
    )
    if not common.any():
        return out
    work = np.column_stack(
        [counts, *[np.where(common, v, 0.0).sum((1, 2)) for part in (a, b) for v in part[1:]]]
    )
    if not np.isfinite(work).all() or np.any(work[counts > 0][:, (2, 4)] <= 0):
        raise ValueError("Nonpositive or undefined supply")
    n, brake_a, supply_a, brake_b, supply_b = work.sum(0).tolist()
    base = np.column_stack([(boot * col).sum(1) for col in work.T])
    valid = base[:, 0] > 0
    size, load1, input1, load2, input2 = base[valid].T

    def delta(estimate, distribution):
        return dict(
            mean=estimate,
            interval=np.percentile(distribution, [5, 95]).tolist() if valid.any() else None,
        )

    out["energy"] = dict(
        left=dict(brake_ev=brake_a, supply_ev=supply_a, fraction=brake_a / supply_a),
        right=dict(brake_ev=brake_b, supply_ev=supply_b, fraction=brake_b / supply_b),
        brake_per_start_ev=delta((brake_a - brake_b) / n, (load1 - load2) / size),
        supply_per_start_ev=delta((supply_a - supply_b) / n, (input1 - input2) / size),
        fraction=delta(brake_a / supply_a - brake_b / supply_b, load1 / input1 - load2 / input2),
        draws=len(boot),
        empty=int((~valid).sum()),
    )
    return out


def compare(rows, decisions, machines, drive, boot):
    def read(idx):
        return select(rows, idx, machines, drive)

    learner = decisions.picks("league")
    a = read(learner)
    out = {}
    for policy in REFERENCES:
        other = np.broadcast_to(decisions.picks(policy), learner.shape)
        out["league-" + policy] = shared(a, read(other), boot)
    for i, j in ((4, 3), (6, 5)):
        # One physical pair, regardless of how many training seeds exist.
        out[scores.game.MOVES[i] + "-" + scores.game.MOVES[j]] = shared(
            read(np.full((1, len(rows)), i)), read(np.full((1, len(rows)), j)), boot
        )
    return out


def report(db):
    panels, decisions = scores.read(db)
    records = (
        row
        for batch in db.batches("measurements", "test", columns=list(COLUMNS))
        for row in batch.to_pylist()
    )
    observed = recover(panels, records)
    out = {}
    for stage, rows in panels.items():
        boot = weights(scores.draw(len(rows)))
        out[stage] = {d: compare(rows, decisions, observed, d, boot) for d in shim_work.game.STARTS}
    return dict(
        dataset=db.sha256,
        script=digest(Path(__file__)),
        reader=digest(Path(shim_work.__file__)),
        measured_starts=8 * len(observed),
        panels=out,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=tables.DEFAULT)
    p.add_argument("--download", action="store_true")
    p.add_argument("--sha256")
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--out", type=Path)
    dest.add_argument("--verify", type=Path)
    args = p.parse_args()
    known = guide.read()["editions"].get("rebuild", {}).get("manifest")
    if not args.sha256 and not known:
        p.error("Supply a trusted release hash or install the Rebuild table guide")
    if args.download:
        if not known or args.sha256 and args.sha256 != known:
            p.error("Download requires the public edition")
        tables.obtain(
            "rebuild", tables=(*scores.TABLES, ("measurements", "test")), out=args.root, limit_mb=48
        )
    out = report(Snapshot(args.root / "rebuild", sha256=args.sha256 or known))
    if args.verify and json.loads(args.verify.read_bytes()) != out:
        raise ValueError("Different work comparison")
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(out, f, indent=2, allow_nan=False)
            f.write("\n")
    print("physical starts checked", out["measured_starts"])
    for name, row in out["panels"]["test"].items():
        print(name, row["league-supervised"])


if __name__ == "__main__":
    main()
