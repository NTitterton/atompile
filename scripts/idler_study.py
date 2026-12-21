"""Study one trained pair policy on a coupled transmission with three rotors."""

import argparse
from pathlib import Path

from nanollm.transmission import play

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "lock", "test", "verify"))
    p.add_argument("--root", type=Path, default=play.RUNS)
    p.add_argument("--plan", type=Path, default=play.PLAN)
    p.add_argument("--arms", nargs="+", choices=play.ARMS)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.arms and args.mode != "fit":
        p.error("Only training can restrict the arms")
    cfg = play.plan(args.plan)
    domain = play.space.Domain()
    if args.mode == "fit":
        with play.workers(args.workers) as pool:
            play.fit(cfg, args.root, domain, args.arms or play.ARMS, pool)
    else:
        receipt = play.lock(cfg, args.root, domain, args.mode == "lock")
        print(receipt["representatives"], flush=True)
        if args.mode == "test":
            with play.workers(args.workers) as pool:
                play.evaluate(args.root, cfg, receipt, pool)
        if args.mode == "verify":
            results = play.evaluate(args.root, cfg, receipt, None)
            print(
                "Verified",
                sum(len(v) for x in results.values() for v in x.values()),
                "test trajectories",
            )
