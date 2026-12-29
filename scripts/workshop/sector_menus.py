"""Draw six legal exchanges per gear body without measuring sector stiffness."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import sector_inputs as s


def setup(avoid, seen):
    global SKIP_SHAPES, SKIP_PAIRS
    SKIP_SHAPES, SKIP_PAIRS = avoid, seen
    s.settings()


def make(q):
    return s.menu(q, SKIP_SHAPES, SKIP_PAIRS)


def create(workers):
    parents, avoid = s.inventory()
    seen = set()
    data = {}
    for part in s.PARTS:
        rows = []
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=get_context("spawn"),
            initializer=setup,
            initargs=(avoid, seen),
        ) as pool:
            for result in pool.map(make, parents[part]):
                rows.append(result)
                if len(rows) % 16 == 0 or len(rows) == len(parents[part]):
                    print("menus", part, len(rows), flush=True)
        data[part] = rows
        drawn, seen = s.used(rows)
        avoid |= drawn
    return data


def report(data):
    sources = [Path(m.__file__) for m in (s, s.archive, s.p, s.p.c, s.p.spring, s.p.caps)] + [
        Path(__file__)
    ]
    return dict(
        version="sector-menus-1",
        protocol=s.PIN,
        payload=s.fingerprint(data),
        sources={q.name: digest(q) for q in sources},
        summary=s.check(data),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 17))
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--report", type=Path, default=s.PLAN)
    p.add_argument("--moves", type=Path, default=s.MOVES)
    m = p.add_mutually_exclusive_group(required=True)
    for op in ("record", "check", "verify"):
        m.add_argument("--" + op, action="store_true")
    a = p.parse_args()
    if a.record:
        if a.report.resolve() == a.moves.resolve() or any(
            q.exists() or q.is_symlink() for q in (a.report, a.moves)
        ):
            p.error("Choose new files")
        for path in (a.report, a.moves):
            s.archive.runs.budget(path.parent, a.reserve_gb, s.LIMIT + 1_000_000)
    data = s.read(a.moves) if a.check else create(a.workers)
    rec = report(data)
    if a.record:
        raw = s.c.encode(data)
        if len(raw) > s.LIMIT:
            raise ValueError("Oversized record")
        with a.moves.open("xb") as fh:
            fh.write(gzip.compress(raw, mtime=0))
        with a.report.open("x") as fh:
            json.dump(rec, fh, indent=2, allow_nan=False)
            fh.write("\n")
    else:
        if rec != json.loads(a.report.read_bytes()) or (a.verify and data != s.read(a.moves)):
            raise ValueError("Different menus")
    print(digest(a.report))


if __name__ == "__main__":
    main()
