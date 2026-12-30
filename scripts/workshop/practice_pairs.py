"""Replay two-letter comparisons separately from the single-prompt leaderboard."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from atompile import practice_pairs as pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("choices", "grade"))
    p.add_argument("--preferences")
    p.add_argument("--answers")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    target = pairs.RECORD if args.stage == "choices" else pairs.RESULT
    if target.is_symlink() or target.exists() != args.verify:
        p.error("Use a fresh output for recording or verify the existing one")
    if args.stage == "choices":
        if args.preferences or args.answers:
            p.error("Only pass answer and preference hashes for grading")
        data = pairs.record()
    else:
        if not args.preferences or not args.answers:
            p.error("Supply the published preference and answer hashes")
        data = pairs.grade(args.preferences, args.answers)
    raw = pairs.packet.encode(data)
    if args.record:
        with target.open("xb") as f:
            f.write(raw)
    if target.read_bytes() != raw:
        raise ValueError("Changed preference record or grades")
    print(args.stage, pairs.packet.sha(raw))


if __name__ == "__main__":
    main()
