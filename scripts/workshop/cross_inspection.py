"""Cross physically committed inspection and repair choices from three training runs."""

import argparse

from atompile import cross_inspection as grades
from atompile.fetch import digest
from nanollm.workshop.indexed_fields import write_once


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("record", "verify"))
    p.add_argument("--picks", required=True)
    p.add_argument("--gears", required=True)
    a = p.parse_args()
    path = grades.RESULT
    verify = a.phase == "verify"
    if path.is_symlink() or path.exists() != verify:
        p.error("Record to a fresh path or verify a completed report")
    result = grades.grade(a.picks, a.gears)
    payload = grades.d.encode(result)
    if len(payload) > grades.d.LIMIT:
        raise ValueError("Oversized score summary")
    write_once(path, payload, verify)
    print(path, digest(path), result["primary"], flush=True)


if __name__ == "__main__":
    main()
