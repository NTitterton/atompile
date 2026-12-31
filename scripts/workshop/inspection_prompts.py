"""Check every one-inspection training marker with all eight continuations."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import inspection_prompts as pack
from nanollm.workshop import protected_trials as io


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "verify"))
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--training", required=True)
    args = parser.parse_args()
    verify = args.phase == "verify"
    target = pack.p.TOKENS
    if target.is_symlink() or target.exists() != verify:
        parser.error("Use record for a new receipt, verify for a published one")
    data = pack.dev.checked(args.training)
    artifact = pack.training(data, args.training, args.checkpoints, reverse=verify, exhaustive=True)
    io.search.src.write_once(target, io.encode(artifact), verify)
    print(target, digest(target))


if __name__ == "__main__":
    main()
