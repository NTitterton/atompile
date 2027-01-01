"""Measure the effect of observing the damaged wheel on the estimated repair quality."""

from __future__ import annotations

import argparse
import math
import shutil

from atompile import support_results as study
from atompile.fetch import digest

p = study.p


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify"))
    parser.add_argument("--questions", required=True)
    parser.add_argument("--choices", required=True)
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    create = args.mode == "record"
    if p.RESULT.is_symlink() or create == p.RESULT.exists():
        raise ValueError("Use record once, then verify")
    result = study.report(args.questions, args.choices)
    output = p.encode(result)
    if len(output) > p.LIMIT:
        raise ValueError("Unexpected result size")
    if create:
        if (
            not math.isfinite(args.reserve_gb)
            or args.reserve_gb < 1
            or shutil.disk_usage(p.RESULT.parent).free < args.reserve_gb * 1e9 + p.LIMIT
        ):
            raise ValueError("Disk reserve")
        with p.RESULT.open("xb") as stream:
            stream.write(output)
    if p.RESULT.read_bytes() != output:
        raise ValueError("Changed comparison")
    print(digest(p.RESULT), result["primary"], len(result["missing"]))


if __name__ == "__main__":
    main()
