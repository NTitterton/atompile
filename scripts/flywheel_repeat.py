"""Repeat just the three nominal points of the S32 flywheel study on a second host."""

from __future__ import annotations

import argparse
from pathlib import Path

import flywheel as fw

from atompile.fetch import atomic_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs/flywheel-repeat"))
    a = parser.parse_args()
    if any(p.resolve().is_relative_to(a.snapshot.resolve()) for p in (a.out, a.runs)):
        parser.error("Keep new measurements outside the dataset")
    bench = fw.Bench(a.snapshot, a.sha256)
    proofs = [bench.proof(fw.Trial(name, case, "S32")) for name, case in fw.CASES.items()]
    jobs = [t for t in fw.comparison() if t.setup == 0]
    rows = list(fw.run(bench, jobs, a.runs, 1))
    atomic_json(
        a.out,
        dict(
            snapshot=a.sha256,
            script=digest(Path(fw.__file__)),
            kernel=digest(fw.coupled.LIBRARY),
            proofs=proofs,
            mode="nominal",
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
