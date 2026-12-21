"""Count incompatible operating conditions and binding design requirements on a fixed menu."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import turn_results as scores

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import turn_arrays as ta

store = scores.store
HARDWARE = ("support", "clearance", "ratio", "phase")


def limits(passes, causes):
    """A set of conditions is minimal if dropping any one makes it feasible."""
    n, k, t = passes.shape
    if (
        not n
        or not k
        or t != len(ta.CASES)
        or passes.dtype != np.bool_
        or not set(HARDWARE).issubset(causes)
        or any(c.shape != passes.shape or c.dtype != np.bool_ for c in causes.values())
        or not np.array_equal(passes, ~np.logical_or.reduce(list(causes.values())))
    ):
        raise ValueError("Inconsistent grade or failure table")
    # Intersect the sets of acceptable actions, treating each request separately.
    feasible = {(): np.ones(n, dtype=bool)}
    blocked = {}
    smallest = np.zeros(n, dtype=np.int8)
    for size in range(1, t + 1):
        for cases in combinations(range(t), size):
            possible = passes[:, :, cases].all(-1).any(-1)
            feasible[cases] = possible
            witness = ~possible
            for subset in combinations(cases, size - 1):
                witness &= feasible[subset]
            smallest[witness & (smallest == 0)] = size
            blocked["+".join(ta.CASES[i] for i in cases)] = int(witness.sum())
    full = feasible[tuple(range(t))]
    if not np.array_equal(full, smallest == 0):
        raise ValueError("Missing explanation for an infeasible request")
    # Keep every early stop and failed work balance. Only diagnose the reported limits.
    violations = {name: bad.any(-1) for name, bad in causes.items()}

    def additional(exclude):
        ok = np.ones((n, k), dtype=bool)
        for name, bad in violations.items():
            if name not in exclude:
                ok &= ~bad
        return int((ok.any(-1) & ~full).sum())

    extra = {
        "+".join(subset): additional(subset)
        for size in (1, 2, len(HARDWARE))
        for subset in combinations(HARDWARE, size)
    }
    counts = np.bincount(smallest, minlength=t + 1).tolist()
    return dict(
        requests=n,
        feasible=counts[0],
        impossible_alone=counts[1],
        incompatible=sum(counts[2:]),
        smallest_block_by_size=counts[1:],
        minimal_blocks=blocked,
        additional_without=extra,
        no_completed_balanced_move=n - counts[0] - extra["+".join(HARDWARE)],
    )


def load(role, cache, db):
    split = "train" if role == "play" else role
    grade = Path(f"reports/full-{split}.json")
    doc = scores.panel.read(grade)
    states = scores.panel.read(Path("reports/full-states.json"))
    cycle = doc["roles"][role]
    if doc["plan"]["schedule"] != store.sim.PIN or doc["plan"]["split"] != split:
        raise ValueError("Different operating conditions")

    def read(name, ref):
        if db is None:
            return store.load(cache, role, name, ref)
        a = ta.read(db, role, name)
        if any(ref[k] != v for k, v in store.info(a, name).items()):
            raise ValueError("Incompatible prompt or grade table")
        return a

    prompts = read("prompts", states["roles"][role]["prompts"])
    raw = read("cycles", cycle["cycles"])
    v = ta.unpack("cycles", raw, prompts["id"].to_pylist())
    if db is None:
        path = store.path(cache, split, "motions")
        if digest(path) != doc["motions"]["sha256"]:
            raise ValueError("Unexpected physical record")
        table = pq.read_table(path)
    else:
        shards = list(db.shards("motions", split))
        if len(shards) != 1 or db.files[shards[0][0]]["sha256"] != doc["motions"]["sha256"]:
            raise ValueError("Different physical record in snapshot")
        table = pa.Table.from_batches(list(db.batches("motions", split, batch_size=4096)))
    if (
        len(table) != doc["motions"]["rows"]
        or v["motion"].max() >= len(table)
        or int(v["passed"].sum()) != cycle["passes"]
        or not np.array_equal(
            v["delivery"],
            np.where(v["passed"], table["delivery_fraction"].to_numpy()[v["motion"]], 0),
        )
    ):
        raise ValueError("Inconsistent grades")
    return digest(grade), prompts.to_pylist(), v, table


def analyze(role, cache, db):
    source, rows, v, table = load(role, cache, db)
    causes = scores.assess_failures(rows, v, table)
    names = np.asarray([r["mesh"] for r in rows])

    def subset(take):
        return limits(v["passed"][take], {k: val[take] for k, val in causes.items()})

    def panel(take):
        return dict(
            total=subset(take),
            by_mesh={k: subset(take & (names == k)) for k in sorted(set(names[take]))},
        )

    result = dict(
        role=role,
        source=source,
        script=digest(Path(__file__)),
        grading=digest(Path(scores.__file__)),
        all=panel(np.ones(len(rows), dtype=bool)),
    )
    if role == "test":
        result["reserved"] = panel(scores.verify_rows(rows))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=ta.ROLES)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--out", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if bool(a.dataset) != bool(a.sha256):
        p.error("Supply a dataset and trusted SHA-256 together")
    db = Snapshot(a.dataset, sha256=a.sha256) if a.dataset else None
    path = a.out or Path(f"reports/turn-limits-{a.role}.json")
    record = analyze(a.role, a.cache, db)
    if not a.verify and not path.exists():
        atomic_json(path, record)
    if scores.panel.read(path) != record:
        raise ValueError("Different physical constraint summary")
    print(a.role, digest(path))
    for key, summary in record["all"]["by_mesh"].items():
        print(key, summary["feasible"], summary["impossible_alone"], summary["incompatible"])
