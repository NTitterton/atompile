"""Prepare, run and repeat the warm-rim practice study."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears import stationary
from nanollm.lammps import Simulator
from nanollm.workshop import warm_starts as p
from nanollm.workshop import warm_steps as m

if __package__:
    from .check_compliance import finite_difference
else:
    from check_compliance import finite_difference


def main():
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("step", choices=("prepare", "confirm", "measure", "repeat"))
    q.add_argument("--inventory", type=Path, default=Path("reports/warm-rim-plan.json"))
    q.add_argument("--sha256")
    q.add_argument("--starts", type=Path, required=True)
    q.add_argument("--root", type=Path, default=Path("runs/warm-rim"))
    q.add_argument("--reserve-gb", type=float, default=10)
    q.add_argument("--library", type=Path, default=stationary.SHARED)
    q.add_argument("--start", type=int, default=0)
    q.add_argument("--end", type=int, default=len(p.jobs(p.settings())))
    q.add_argument("--workers", type=int, default=1)
    a = q.parse_args()
    if a.step in ("prepare", "confirm"):
        spec = p.prepare(p.settings(), a.starts, Simulator.local(), a.library, finite_difference)
        if a.step == "prepare":
            if a.inventory.exists():
                q.error("Use a new path")
            a.inventory.parent.mkdir(parents=True, exist_ok=True)
            m.require_space(a.inventory.parent, a.reserve_gb, 200000)
            m.exact(a.inventory, (json.dumps(spec, indent=2, allow_nan=False) + "\n").encode())
        if spec != json.loads(a.inventory.read_bytes()):
            raise ValueError("Initial controls changed")
        print(digest(a.inventory), len(spec["cases"]), spec["first_steps"])
        return
    if not a.sha256:
        q.error("Supply the verified inventory digest")
    _, spec = m.validated(a.inventory, a.sha256, a.library)
    if not 0 <= a.start < a.end <= len(spec["cases"]) or not 1 <= a.workers <= 16:
        q.error("Bad worker count or range")
    if a.root.is_symlink():
        q.error("Provide a regular output directory")
    a.root.mkdir(parents=True, exist_ok=True)
    m.require_space(a.root, a.reserve_gb, 5_000_000 * a.workers)
    root = a.root.resolve()
    m.exact(root / "plan.sha256", (a.sha256 + "\n").encode())
    indices = list(range(a.start, a.end))
    if a.step == "repeat":
        indices.reverse()
    jobs = [
        (root, a.starts, a.library, a.inventory, a.sha256, i, a.step, a.reserve_gb) for i in indices
    ]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = dict(pool.map(m.worker, jobs))
    if set(results) != {spec["cases"][i]["id"] for i in indices}:
        raise ValueError("Incomplete range")
    print(a.step, len(results), "triplets", sum(results.values()), "completed steps")


if __name__ == "__main__":
    main()
