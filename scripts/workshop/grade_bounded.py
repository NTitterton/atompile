"""Compare sealed votes from both model paths with every measured child."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from atompile import bounded_results as grade
from atompile.fetch import digest
from nanollm.workshop import bounded_players as policy
from nanollm.workshop import new_loads as forces

w = forces.w
OUT = Path("reports/bounded-chains.json")
DETAIL = Path("reports/bounded-chains.json.gz")


def main():
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("mode", choices=("record", "verify"))
    c.add_argument("--picks", required=True)
    c.add_argument("--loads", required=True)
    c.add_argument("--reserve-gb", type=float, default=12)
    a = c.parse_args()
    repeat = a.mode == "verify"
    if not repeat:
        if any(p.is_symlink() or p.exists() for p in (OUT, DETAIL)):
            c.error("Need fresh results")
        w.cp.BUDGET(OUT.parent, a.reserve_gb, 3_000_000)
    record, rows, _, _ = policy.locked(a.picks)
    scores = forces.measured(record["plan"], a.picks, a.loads)
    out, detail = grade.analyze(rows, scores, record)
    blob = gzip.compress(w.t.canonical(detail), compresslevel=6, mtime=0)
    w.storage.write_once(DETAIL, blob, repeat)
    report = dict(
        version="bounded-results-3",
        protocol=w.a.RULES,
        plan=record["plan"],
        picks=a.picks,
        loads=a.loads,
        engine=digest(Path(grade.__file__)),
        script=digest(Path(__file__)),
        detail=digest(DETAIL),
        **out,
    )
    w.storage.write_once(OUT, w.t.canonical(report), repeat)
    print(digest(OUT), out["primary"], flush=True)


if __name__ == "__main__":
    main()
