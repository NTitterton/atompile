"""Pair Inkling's decisions with frozen GPT-OSS and a simple rule on the same questions."""

import argparse

from atompile import inkling_practice as s
from atompile.fetch import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("record", "replay", "answers", "gpt", "proof"):
        p.add_argument("--" + field, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", action="store_true")
    mode.add_argument("--check", action="store_true")
    a = p.parse_args()
    result, texts = s.grade(a.record, a.replay, a.answers, a.gpt, a.proof)
    paths = (s.RESULT, *s.EXAMPLES)
    if any(path.is_symlink() or path.exists() != a.check for path in paths):
        p.error("Use fresh outputs or compare the existing report and submissions")
    for path, raw in zip(paths, (s.packet.encode(result), *texts), strict=True):
        if a.save:
            with path.open("xb") as f:
                f.write(raw)
        if path.read_bytes() != raw:
            raise ValueError("Different comparative results")
    print("checked", digest(s.RESULT))


if __name__ == "__main__":
    main()
