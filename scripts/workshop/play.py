"""Train, resume or replay the opposing policies on the actual repair game."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanollm.posttrain import backbone, text
from nanollm.rival import league
from nanollm.workshop import contest, study, supervised


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--supervised", type=Path, default=study.ROOT / "supervised")
    cli.add_argument("--out", type=Path, default=study.ROOT / "league")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--rounds", type=int, help="Stop after this many cumulative updates")
    cli.add_argument("--guard-service", action="store_true")
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Reconstruct choices, rewards, promotions and tester updates",
    )
    cli.add_argument(
        "--check-gradients",
        action="store_true",
        help="With --verify, also reproduce designer updates using CUDA and saved states",
    )
    opt = cli.parse_args()
    if opt.check_gradients and not opt.verify:
        cli.error("Use --check-gradients with --verify")
    if opt.workers not in range(1, 65):
        cli.error("Expected 1 to 64 simulator threads")
    with league.lock(opt.supervised, verify=True), league.lock(opt.out, verify=opt.verify):
        anchor = supervised.chosen(opt.supervised)
        if opt.verify and not opt.check_gradients:
            contest.train(opt.out, anchor, limit=opt.rounds)
            return

        from nanollm.workshop import blocks

        with blocks.Guard(mib=3840, reserve=6_000_000_000, local=opt.guard_service) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss"))
            codec = text.Encoding("gpt-oss")
            with ThreadPoolExecutor(opt.workers) as pool:
                contest.train(
                    opt.out,
                    anchor,
                    pool=None if opt.verify else pool,
                    net=net,
                    codec=codec,
                    check=check,
                    reserve=opt.reserve_gb,
                    limit=opt.rounds,
                    recompute=opt.check_gradients,
                )
            print(blocks.stats())


if __name__ == "__main__":
    main()
