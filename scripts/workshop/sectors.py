"""Record or independently repeat the sector response calculations."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from atompile.fetch import digest
from nanollm.workshop import sector_answers as a


def calculate(rows, workers):
    data = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for r, measured in zip(rows, pool.map(a.evaluate, rows), strict=True):
            a.validate(r, measured)
            data.append(measured)
            if len(data) % 8 == 0 or len(data) == len(rows):
                print("measured", len(data), "of", len(rows), "parents", flush=True)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=a.inputs.PARTS)
    p.add_argument("--seal", required=True)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 17))
    p.add_argument("--reserve-gb", type=float, default=10)
    g = p.add_mutually_exclusive_group(required=True)
    for operation in ("record", "verify", "check"):
        g.add_argument("--" + operation, action="store_true")
    args = p.parse_args()
    stage = args.panel
    a.seal(stage, args.seal)
    q = a.BRIEFS[stage]
    output = a.measurements(stage)
    if args.record:
        if any(p.exists() or p.is_symlink() for p in (q, output)):
            p.error("A result already exists")
        a.inputs.archive.runs.budget(q.parent, args.reserve_gb, a.inputs.LIMIT + 1_000_000)
    rows = a.menus(stage)
    data = a.load(stage, rows) if args.check else calculate(rows, args.workers)
    report = a.receipt(stage, args.seal, rows, data)
    if args.record:
        raw = a.c.encode(data)
        if len(raw) > a.inputs.LIMIT:
            raise ValueError("Oversized data")
        with output.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
        with q.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    elif report != json.loads(q.read_bytes()) or (args.verify and a.inputs.read(output) != data):
        raise ValueError("Different sector measurements")
    print(digest(q))


if __name__ == "__main__":
    main()
