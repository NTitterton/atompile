"""Recheck the pilots on public records only. This cannot open the new split."""

import argparse

from atompile import inspection_history as m
from atompile.fetch import digest
from nanollm.workshop import protected_trials as t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record", "verify"))
    args = p.parse_args()
    if m.OUT.is_symlink() or m.OUT.exists() != (args.mode == "verify"):
        p.error("Use record for a new file or verify to check the previous report")
    result = m.pilot()
    t.search.src.write_once(m.OUT, t.encode(result), args.mode == "verify")
    print(m.OUT, digest(m.OUT), result["estimates"]["conditional"]["caught"], result["pooling"])


if __name__ == "__main__":
    main()
