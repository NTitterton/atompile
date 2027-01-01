"""Tokenize both splits without a force archive or any test responses."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import support_prompts as prompt

p = prompt.p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "verify"))
    parser.add_argument("--questions", required=True)
    parser.add_argument("--training", required=True)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--reserve-gb", type=float, default=10)
    a = parser.parse_args()
    verify = a.phase == "verify"
    if p.TOKENS.is_symlink() or verify != p.TOKENS.exists():
        parser.error("Expected a new receipt to record or existing receipt to verify")
    note = prompt.tokenize(a.checkpoints, a.questions, a.training, reverse=verify)
    raw = p.encode(note)
    if len(raw) > p.LIMIT:
        raise ValueError("Oversized receipt")
    if not verify:
        prompt.common.cache.budget(p.TOKENS.parent, a.reserve_gb, p.LIMIT)
        with p.TOKENS.open("xb") as file:
            file.write(raw)
    if raw != p.TOKENS.read_bytes():
        raise ValueError("Changed support tokens")
    print(digest(p.TOKENS))


if __name__ == "__main__":
    main()
