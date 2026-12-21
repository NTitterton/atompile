"""Identify exact coordinate repeats and assign reduced-composition groups to all frames."""

import argparse
from pathlib import Path

import pyarrow as pa

from atompile.index import build

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", type=Path, default=Path("artifacts/inventory"))
    p.add_argument("--data", type=Path, default=Path("artifacts/atompile"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/geometry-index"))
    p.add_argument("--reserve-gb", type=float, default=10)
    args = p.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    report = build(args.inventory, args.data, args.dest, args.reserve_gb)
    print(report["totals"])
    print(report["splits"])
