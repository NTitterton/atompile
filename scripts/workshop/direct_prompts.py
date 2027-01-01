"""Check direct event prompts with the two local tokenizers. No model weights or answer tables."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import direct_prompts as enc

d = enc.d


def main():
    import shutil

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("record", "verify"))
    p.add_argument("--archive", type=Path, default=Path("artifacts/experiments/event-prompts"))
    p.add_argument("--checkpoints", type=Path, default=Path(".local/checkpoints"))
    args = p.parse_args()
    reverse = args.action == "verify"
    if d.TOKENS.is_symlink() or d.TOKENS.exists() != reverse:
        p.error("Use a fresh receipt to record or an existing copy to verify")
    result = enc.encode(args.archive, args.checkpoints, reverse=reverse)
    result["script"] = digest(Path(__file__))
    raw = d.e.files.encode(result)
    if len(raw) > 131072:
        raise ValueError("Oversized receipt")
    if not reverse:
        if shutil.disk_usage(d.TOKENS.parent).free < 10000000:
            p.error("Reserve space before recording")
        with d.TOKENS.open("xb") as f:
            f.write(raw)
    if raw != d.TOKENS.read_bytes():
        raise ValueError("Different marker or tokenizer")
    print(digest(d.TOKENS), {k: v["total"] for k, v in result["models"].items()})


if __name__ == "__main__":
    main()
