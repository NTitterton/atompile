"""Record out-of-fold priors or verify them by an independent partition method."""

import argparse

from atompile import inspection_training as dev
from atompile.fetch import digest
from nanollm.workshop import protected_trials as io


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("record", "verify"))
    args = parser.parse_args()
    verify = args.stage == "verify"
    output = dev.p.DEV
    if output.is_symlink() or output.exists() != verify:
        parser.error("Record only new files and verify only existing files")
    obj = dev.build(subtract=verify)
    io.search.src.write_once(output, io.encode(obj.receipt), verify)
    print(output, digest(output), obj.receipt["teaching"])


if __name__ == "__main__":
    main()
