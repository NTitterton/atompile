"""Fit or resume the 120B repair adapter on all completed, verified cache parts."""

import argparse
from pathlib import Path

import torch

from nanollm.posttrain import backbone, text
from nanollm.rival import game, league
from nanollm.workshop import cache, head, study, supervised


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training", type=Path, default=game.RUNS / "training")
    cli.add_argument("--cache", type=Path, default=study.ROOT / "cache")
    cli.add_argument("--out", type=Path, default=study.ROOT / "supervised")
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--guard-service", action="store_true")
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Check the selected checkpoint and its five alternatives without training",
    )
    opt = cli.parse_args()
    if opt.verify:
        print(supervised.chosen(opt.out))
        return

    from nanollm.workshop import blocks

    codec = text.Encoding("gpt-oss")
    with league.lock(opt.out, verify=False):
        cfg = study.settings()["supervise"]
        cache.budget(opt.out, opt.reserve_gb, 96_000_000)
        with league.lock(opt.cache, verify=True):
            sets, stamps = supervised.open_parts(opt.cache, opt.training, codec)
            with blocks.Guard(mib=3840, reserve=6_000_000_000, local=opt.guard_service) as check:
                net = blocks.Weights(backbone.checkpoint("gpt-oss"))
                torch.manual_seed(cfg["seed"])
                editor = head.build(net, codec, head.Tuning(**study.settings()["tuning"]))
                result = supervised.train(opt.out, editor, cfg, sets, stamps, check)
                print("Selected", result["selected"], blocks.stats())


if __name__ == "__main__":
    main()
