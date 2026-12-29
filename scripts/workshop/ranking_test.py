"""Record and independently repeat the 335 new Sectors menus."""

import gzip
import json
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from nanollm.workshop import ranking_loads as v


def calculate(rows, workers):
    data = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for r, item in zip(rows, pool.map(v.a.evaluate, rows), strict=True):
            v.a.validate(r, item)
            data.append(item)
            if len(data) % 8 == 0 or len(data) == len(rows):
                print("measured", len(data), "of", len(rows), "parents", flush=True)
    return data


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--seal", required=True)
    p.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    p.add_argument("--reserve-gb", type=float, default=10)
    mode = p.add_mutually_exclusive_group(required=True)
    for step in ("record", "verify", "check"):
        mode.add_argument("--" + step, action="store_true")
    a = p.parse_args()
    k = v.k
    rows, training, _, _ = v.sealed(a.seal)
    v.regressions(training)
    if a.record:
        if any(f.exists() or f.is_symlink() for f in (k.MEASURES, k.RECORDS)):
            p.error("Expected a fresh destination")
        k.q.archive.runs.budget(k.MEASURES.parent, a.reserve_gb, k.q.LIMIT + 1_000_000)
    data = k.q.read(k.RECORDS) if a.check else calculate(rows, a.workers)
    report = v.receipt(a.seal, rows, data)
    if a.record:
        raw = k.c.encode(data)
        if len(raw) > k.q.LIMIT:
            raise ValueError("Oversized measurements")
        with k.RECORDS.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
        with k.MEASURES.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    elif k.c.encode(k.read(k.MEASURES)) != k.c.encode(report) or (
        a.verify and k.q.read(k.RECORDS) != data
    ):
        raise ValueError("Different sector responses")
    print("test", v.digest(k.MEASURES))


if __name__ == "__main__":
    main()
