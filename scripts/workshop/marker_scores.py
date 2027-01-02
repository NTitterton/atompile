"""Compare order sensitivity and gear choices with the sealed Two Cuts measurements."""

import argparse

from atompile import marker_scores as g
from atompile.fetch import digest
from nanollm.workshop.indexed_fields import write_once


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("record", "verify"))
    p.add_argument("--choices", required=True)
    p.add_argument("--scores", required=True)
    args = p.parse_args()
    check = args.phase == "verify"
    if g.REPORT.is_symlink() or g.REPORT.exists() != check:
        p.error("Record once and then verify")
    report = g.grade(args.choices, args.scores)
    write_once(g.REPORT, g.d.encode(report), check)
    print(g.REPORT, digest(g.REPORT), report["primary"], flush=True)


if __name__ == "__main__":
    main()
