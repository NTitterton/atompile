"""Prepare or verify the portable shaft-swap benchmark and eight force examples."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from atompile import shaft

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--examples", type=Path, default=shaft.EXAMPLES)
    parser.add_argument("--archive", type=Path, default=shaft.ARCHIVE)
    parser.add_argument("--dest", type=Path, default=shaft.ROOT)
    args = parser.parse_args()
    if args.verify:
        shaft.validate(args.dest)
    else:
        shaft.build(args.dest, args.examples, args.archive)
    for path in sorted(args.dest.glob("*.parquet")):
        print(path, pq.ParquetFile(path).metadata.num_rows)
