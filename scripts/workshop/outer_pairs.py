"""Record or reproduce both sets of input tokens without loading the model."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import outer_pairs as enc
from nanollm.workshop.indexed_fields import write_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("tokens", "rebuild"))
    parser.add_argument("--questions", required=True)
    parser.add_argument("--checkpoints", type=Path, default=Path(".local/checkpoints"))
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    a = parser.parse_args()
    verify = a.phase == "rebuild"
    path = enc.outer.TOKENS
    if path.is_symlink() or path.exists() != verify:
        raise ValueError("Choose a new report or verify an existing one")
    doc = enc.tokenize(a.questions, a.checkpoints, reverse=verify)
    body = enc.d.encode(doc)
    if len(body) > enc.d.LIMIT:
        raise ValueError("Too many prompt records")
    enc.common.cache.budget(path.parent, a.reserve_gb, len(body) * 2)
    write_once(path, body, verify)
    print(path, digest(path), doc["nonpad"], doc["markers"], flush=True)


if __name__ == "__main__":
    main()
