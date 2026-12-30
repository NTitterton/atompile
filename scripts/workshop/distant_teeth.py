"""Repeat local edits using Fixed Rim training settings only."""

import argparse
from pathlib import Path

from nanollm.workshop import distant_teeth as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=study.study.tables.ROOT)
    how = p.add_mutually_exclusive_group(required=True)
    how.add_argument("--record", action="store_true")
    how.add_argument("--verify", action="store_true")
    how.add_argument("--check", action="store_true")
    opts = p.parse_args()
    if not opts.check:
        study.build(opts.archive, opts.verify)
    print(study.replay()["paths"])


if __name__ == "__main__":
    main()
