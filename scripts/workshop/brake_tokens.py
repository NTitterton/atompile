"""Lock tokenization from the drawings alone and recover the games from training measurements."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import brake_tokens as enc
from nanollm.workshop.indexed_fields import write_once

p, d = enc.p, enc.d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("tokens", "retokenize", "tasks", "rebuild"))
    parser.add_argument("--design", required=True)
    parser.add_argument("--training")
    parser.add_argument("--checkpoints", type=Path, default=Path(".local/checkpoints"))
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    a = parser.parse_args()
    verify = a.phase in ("retokenize", "rebuild")
    inputs = a.phase in ("tokens", "retokenize")
    if inputs == bool(a.training):
        parser.error("Use --training only to assemble the training table")
    target = p.TOKENS if inputs else p.TASKS
    if target.is_symlink() or target.exists() != verify:
        raise ValueError("Make a fresh file or verify the published one")
    if inputs:
        doc = enc.tokenize(a.design, a.checkpoints, reverse=verify, exhaustive=True)
        print(doc["nonpad"], "tokens", doc["markers"], "queries", flush=True)
    else:
        doc = enc.tasks.create(a.design, a.training)
        print(doc["summary"], flush=True)
    data = d.encode(doc)
    if len(data) > d.LIMIT:
        raise ValueError("Exceeded table size limit")
    if not verify:
        enc.common.cache.budget(target.parent, a.reserve_gb, 2 * d.LIMIT)
    write_once(target, data, verify)
    print(target, digest(target), flush=True)


if __name__ == "__main__":
    main()
