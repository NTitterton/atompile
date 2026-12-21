"""Check matched disturbed installations at smaller time steps after seeing coarse outcomes."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import flywheel as fw

from atompile.fetch import atomic_json, digest

# Chosen from the Mac 20 fs comparison. The full grid is repeated on the Mac.
RECHECK = (("B", 2), ("B", 3), ("B", 4), ("C", 3))


def long_trials():
    """Repeat the earlier four 10 fs trajectories before testing 5 fs in the extended build."""
    for dt in (0.01, 0.005):
        for name in ("A", "B"):
            for wheel in ("S32", "none"):
                yield fw.Trial(name, fw.CASES[name], wheel, dt=dt, pitches=96)


def trials(recheck):
    base = [t for t in fw.comparison() if t.setup and t.dt == 0.02]
    for dt in (0.01, 0.005):
        for t in base:
            if recheck and (t.name, t.setup) not in RECHECK:
                continue
            if dt == 0.01 and t.setup in (1, 5, 7):
                continue
            yield replace(t, dt=dt)
    if recheck:
        for wheel in ("S32", "none"):
            yield fw.Trial("B", fw.CASES["B"], wheel, dt=0.01, pitches=96)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs/flywheel"))
    p.add_argument("--workers", type=int, default=2)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--recheck", action="store_true", help="Only the second-host subset")
    choice.add_argument(
        "--long", action="store_true", help="Use scripts/long_flywheel.py for 96 pitches"
    )
    a = p.parse_args()
    if not 1 <= a.workers <= 8 or any(
        path.resolve().is_relative_to(a.snapshot.resolve()) for path in (a.out, a.runs)
    ):
        p.error("Use one to eight workers and write outside the snapshot")
    bench = fw.Bench(a.snapshot, a.sha256)
    proofs = [bench.proof(fw.Trial(name, case, "S32")) for name, case in fw.CASES.items()]
    jobs = long_trials() if a.long else trials(a.recheck)
    rows = list(fw.run(bench, list(jobs), a.runs, a.workers))
    atomic_json(
        a.out,
        dict(
            snapshot=a.sha256,
            script=digest(Path(fw.__file__)),
            kernel=digest(fw.coupled.LIBRARY),
            proofs=proofs,
            mode="long" if a.long else "recheck" if a.recheck else "refine",
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
