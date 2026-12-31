"""Check both single-token continuations of every signed query."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import sign_prompts as enc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("record", "check"))
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    check = args.stage == "check"
    target = enc.p.TOKENS
    if target.is_symlink() or target.exists() != check:
        parser.error("Record only new files or check existing files")
    item = enc.tokenize(
        enc.p.locked(args.plan), args.plan, args.checkpoints, reverse=check, exhaustive=True
    )
    encoded = enc.p.encode(item)
    if not check:
        with target.open("xb") as f:
            f.write(encoded)
    if target.read_bytes() != encoded:
        raise ValueError("Different GPT-OSS token or prompt receipt")
    print(target, digest(target), flush=True)


if __name__ == "__main__":
    main()
