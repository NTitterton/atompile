"""Compute or check GPT-OSS token and activation caches for finished Rivals trajectories."""

import argparse
from pathlib import Path

from nanollm.posttrain import backbone, text
from nanollm.rival import game, league
from nanollm.workshop import cache, study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cfg = game.settings()["training"]
    cli.add_argument("--training", type=Path, default=game.RUNS / "training")
    cli.add_argument("--out", type=Path, default=study.ROOT / "cache")
    cli.add_argument("--seeds", type=int, nargs="+", choices=cfg["seeds"], default=cfg["seeds"])
    cli.add_argument("--arms", nargs="+", choices=cfg["arms"], default=cfg["arms"])
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument(
        "--guard-service",
        action="store_true",
        help="Pause while the existing loopback vLLM server is busy",
    )
    cli.add_argument(
        "--rehearse",
        type=int,
        help="Use the first N completed rounds in a separate output directory",
    )
    opt = cli.parse_args()
    if opt.rehearse is not None and (
        opt.out.resolve() == (study.ROOT / "cache").resolve()
        or opt.rehearse not in range(1, cfg["rounds"])
    ):
        cli.error("Use a separate --out for rehearsals of 1 to 47 rounds")
    codec = text.Encoding("gpt-oss")

    def run(net=None, check=None):
        for arm in opt.arms:
            for seed in opt.seeds:
                cache.unit(
                    opt.out,
                    opt.training,
                    codec,
                    seed,
                    arm,
                    net=net,
                    check=check,
                    reserve=opt.reserve_gb,
                    limit=opt.rehearse,
                )

    with league.lock(opt.out, verify=opt.verify):
        if opt.verify:
            run()
        else:
            from nanollm.workshop import blocks

            with blocks.Guard(mib=3840, reserve=6_000_000_000, local=opt.guard_service) as check:
                run(blocks.Weights(backbone.checkpoint("gpt-oss")), check)
                print(blocks.stats())


if __name__ == "__main__":
    main()
