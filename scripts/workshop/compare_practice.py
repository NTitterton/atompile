"""Recreate every public practice submission, score and paired comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from atompile import practice_compare as c


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores")
    p.add_argument("--replay")
    p.add_argument("--answers")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    files = (*c.EXAMPLE, c.RESULT)
    if args.record:
        if any(k.exists() or k.is_symlink() for k in files):
            p.error("Use a fresh output directory")
        if not all((args.scores, args.replay, args.answers)):
            p.error("Provide all three receipt digests")
        old = {}
    else:
        old = c.s.parse(c.RESULT.read_bytes())
    scores = args.scores or old["record"]
    replay = args.replay or old["replay"]
    answers = args.answers or old["answers"]
    report, example = c.reproduce(scores, replay, answers)
    blob = (
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        + b"\n"
    )
    for path, raw in zip(files, (*example, blob), strict=True):
        if args.record:
            with path.open("xb") as f:
                f.write(raw)
        if path.read_bytes() != raw:
            raise ValueError("Different submissions or report")
    print(c.a.sha(blob), len(report["scores"]), len(report["paired"]))


if __name__ == "__main__":
    main()
