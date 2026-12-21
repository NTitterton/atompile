"""Check frame order or run the reserved moving-system study with fixed policies."""

import argparse
import json
from pathlib import Path

from atompile import md22_motion as motion


def run(args):
    if args.command == "prepare":
        return motion.prepare()
    if args.command in ("predict", "radial"):
        from nanollm.directions import trajectory

        if args.command == "radial":
            return trajectory.control(motion.WORK)
        return trajectory.predict(motion.WORK, args.models, args.token_budget)
    if args.command == "report":
        return motion.publish(models=args.models)
    result = motion.check(models=args.models)
    if not motion.consistent(result, motion.index.load(motion.REPORT)):
        raise ValueError("Published motion report differs")
    return result["scores"]["force_minus"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "radial", "predict", "report", "verify"))
    p.add_argument("--models", type=Path, default=motion.MODELS)
    p.add_argument("--token-budget", type=int, default=8192)
    print(json.dumps(run(p.parse_args()), indent=2))
