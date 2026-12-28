"""Check supplied and delivered work for the starts that both Shims designers pass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile import comparison, drive_choices, guide, tables
from atompile import shim_game as game
from atompile import shim_results as pairs
from atompile.fetch import digest
from atompile.snapshot import Snapshot

CONTROLS = ("supervised", "direct", "best", "neighbors", "fixed", "base")
COLUMNS = (
    "id",
    "candidate",
    "drive",
    "case",
    "admissible",
    "credit",
    "load_work_ev",
    "positive_work_ev",
    "delta_energy_ev",
    "ideal_work_ev",
    "driver_start",
    "span_angstrom",
    "axial_angstrom",
    "clock",
    "pitch_ps",
    "load_pn_nm",
    "scale",
    "cold",
)


def recover(rows, measurements):
    """Check every launch against the installation, six commands and game scores."""
    machines = {}
    for uid, r in rows.items():
        for j in set(r["candidate"]):
            machines[uid, j] = {d: {} for d in game.STARTS}
    for v in measurements:
        key = v["id"], v["candidate"]
        d, c = v["drive"], v["case"]
        if (
            type(v["candidate"]) is not int
            or key not in machines
            or d not in game.STARTS
            or c not in game.CASES
            or c in machines[key][d]
        ):
            raise ValueError("Unexpected physical start")
        row = rows[key[0]]
        start, dx, dz, pitch, load, scale = drive_choices.condition(
            row["installation"], game.settings()
        )
        b = row["machines"][row["candidate"].index(key[1])]
        expected = dict(
            driver_start=start,
            clock=(b["clock"] - start) % 16,
            span_angstrom=b["span"] + dx,
            axial_angstrom=b["axial"] + dz,
            pitch_ps=pitch,
            load_pn_nm=-load if c.endswith("reverse") else load,
            cold=c.startswith("cold"),
            scale=scale,
        )
        if any(v[k] != x for k, x in expected.items()):
            raise ValueError("Launch does not match the mounting or operating point")
        machines[key][d][c] = v

    recovered = {}
    for (uid, j), counts in machines.items():
        row = rows[uid]
        k = row["candidate"].index(j)
        bits = row["passed"][k]
        values = comparison.both(
            dict(
                speed_passed=sum(bits[:4]),
                torque_passed=sum(bits[4:]),
                passed=sum(bits),
                score=row["score"][k],
                work_tiebreak=row["work"][k],
            ),
            counts,
        )
        if [int(ok) for d in game.STARTS for ok, *_ in values[d]] != bits:
            raise ValueError("Pass in the wrong drive, direction or start")
        recovered[uid, j] = values
    return recovered


def select(items, machines, role, drive):
    values = []
    for row, actions in items:
        keys = [(role, s if role in pairs.ROLES else None) for s in pairs.SEEDS]
        values.append([machines[row["id"], actions[k]["candidate"]][drive] for k in keys])
    # Axes after unstacking: installation, training seed and start.
    ok, _, work, supply = np.moveaxis(np.asarray(values), -1, 0)
    return ok.astype(bool), work, supply


def shared(a, b, draws):
    common = a[0] & b[0]
    counts = common.sum((1, 2))
    result = dict(
        installations=len(common),
        trials=int(common.size),
        passed_by_seed=[p[0].sum((0, 2)).tolist() for p in (a, b)],
        common_by_seed=common.sum((0, 2)).tolist(),
        shared=int(counts.sum()),
        sites=int(np.count_nonzero(counts)),
        energy=None,
    )
    if not common.any():
        return result

    # Keep every eligible seed-start pair for a resampled installation together.
    work = np.stack([np.where(common, x, 0.0).sum((1, 2)) for p in (a, b) for x in p[1:]], axis=1)
    if not np.isfinite(work).all() or (work[:, 1::2][counts > 0] <= 0).any():
        raise ValueError("Invalid energy for common passes")

    def totals(load, supply):
        return dict(load_ev=load, supply_ev=supply, fraction=load / supply)

    x, y, u, v = work.sum(0).tolist()
    # Bin counts use less memory than materializing all the copied trials.
    weights = np.zeros((len(draws), len(counts)), dtype=np.int32)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    samples = np.column_stack([(weights * col).sum(1) for col in work.T])
    valid = (samples[:, 1] > 0) & (samples[:, 3] > 0)
    m, n, s, t = samples[valid].T
    diffs = m / n - s / t
    result["energy"] = dict(
        league=totals(x, y),
        reference=totals(u, v),
        fraction_delta=x / y - u / v,
        draws=len(draws),
        empty=int((~valid).sum()),
        interval=None if not len(diffs) else np.percentile(diffs, [5, 95]).tolist(),
    )
    return result


def report(db):
    groups = pairs.read(db)
    rows = {r["id"]: r for items in groups.values() for r, _ in items}
    measurements = (
        v
        for batch in db.batches("measurements", "test", columns=list(COLUMNS))
        for v in batch.to_pylist()
    )
    machines = recover(rows, measurements)
    panels = {}
    for panel, items in groups.items():
        draws = pairs.bootstrap(len(items), 2731506)
        panels[panel] = {}
        for drive in game.STARTS:
            a = select(items, machines, "league", drive)
            panels[panel][drive] = {
                role: shared(a, select(items, machines, role, drive), draws) for role in CONTROLS
            }
    return dict(
        script=digest(Path(__file__)),
        dataset=db.sha256,
        measurements=8 * len(machines),
        panels=panels,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=tables.DEFAULT)
    p.add_argument("--download", action="store_true")
    p.add_argument("--sha256", help="Manifest digest for a full local release")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path)
    output.add_argument("--verify", type=Path)
    args = p.parse_args()
    known = guide.read()["editions"].get("shims", {}).get("manifest")
    if not (args.sha256 or known):
        p.error("Supply a release hash or a guide containing Shims")
    if args.download:
        if not known or args.sha256 and args.sha256 != known:
            p.error("Use the public edition when downloading")
        tables.obtain(
            "shims", tables=[*pairs.TEST, ("measurements", "test")], out=args.root, limit_mb=20
        )
    summary = report(Snapshot(args.root / "shims", sha256=args.sha256 or known))
    if args.verify and json.loads(args.verify.read_bytes()) != summary:
        raise ValueError("Different matched energy report")
    text = json.dumps(summary, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
