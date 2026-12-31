"""Compute paired prospective outcomes from the two measurement archives and locked choices."""

import argparse
import gzip
import json

from atompile import neighbor_results as results
from atompile.fetch import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "verify"))
    parser.add_argument("--picks", required=True)
    parser.add_argument("--measurements", required=True)
    a = parser.parse_args()
    verify = a.phase == "verify"
    if any(q.exists() != verify or q.is_symlink() for q in (results.OUT, results.DETAIL)):
        parser.error("Provide fresh output paths or verify existing results")
    data, detail = results.grade(a.picks, a.measurements)
    if not verify:
        with results.DETAIL.open("xb") as f:
            f.write(gzip.compress(detail, mtime=0))
        with results.OUT.open("xb") as f:
            f.write(results.encode(dict(**data, archive=digest(results.DETAIL))))
    record = json.loads(results.OUT.read_bytes())
    if (
        results.encode(dict(**data, archive=digest(results.DETAIL))) != results.OUT.read_bytes()
        or results.encode(results.archive(results.DETAIL, record["archive"], results.DETAIL_LIMIT))
        != detail
    ):
        raise ValueError("Changed report or per-draft grades")
    print("Neighbor Repairs", digest(results.OUT))
    for name, comparison in data["cases"]["observed"]["comparisons"].items():
        print(name, comparison["fallback"], flush=True)


if __name__ == "__main__":
    main()
