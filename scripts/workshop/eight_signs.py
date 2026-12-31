"""Extract historical answers and prospective elastic estimates without new forces."""

import argparse

from atompile import eight_signs as data
from atompile.fetch import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "check"))
    args = parser.parse_args()
    dest = data.PLAN
    if dest.is_symlink() or dest.exists() != (args.mode == "check"):
        parser.error("Record only new files or check existing files")
    report = data.build()
    expected = data.encode(report)
    if args.mode == "record":
        with dest.open("xb") as f:
            f.write(expected)
    if dest.read_bytes() != expected:
        raise ValueError("Sign inputs differ")
    print(digest(dest), report["positives"], len(report["evaluation"]))


if __name__ == "__main__":
    main()
