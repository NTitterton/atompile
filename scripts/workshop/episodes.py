"""Prepare or continue the shared 120B run under the two-round return rule."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanollm.posttrain import backbone, text
from nanollm.rival import league
from nanollm.workshop import episodes, study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "train", "verify", "gradients"))
    p.add_argument("--training", type=Path, default=study.ROOT)
    p.add_argument("--root", type=Path, default=episodes.ROOT / "league")
    p.add_argument("--workers", type=int, choices=range(1, 33), default=4)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--rounds", type=int)
    backend = p.add_mutually_exclusive_group()
    backend.add_argument("--resident", action="store_true")
    backend.add_argument("--guard-service", action="store_true")
    a = p.parse_args()
    prepare = a.stage == "prepare"
    verify = a.stage in ("verify", "gradients")
    use_gpu = a.stage in ("train", "gradients")
    if prepare and a.rounds is not None or not use_gpu and (a.resident or a.guard_service):
        p.error("Use prepare without --rounds and choose a GPU mode only for train or gradients")
    if not 1 <= a.reserve_gb <= 100_000:
        p.error("Expected a disk reserve in decimal GB")
    if a.root.resolve() in (
        a.training.resolve(),
        (a.training / "league").resolve(),
        (a.training / "supervised").resolve(),
    ):
        p.error("Choose an independent output directory")
    count = episodes.settings()["training"]["shared"] if prepare else a.rounds
    with (
        league.lock(a.training / "supervised", verify=True),
        league.lock(a.training / "league", verify=True),
        league.lock(a.root, verify=verify),
    ):
        if not use_gpu:
            episodes.run(a.training, a.root, limit=count, reserve=a.reserve_gb, prepare=prepare)
            return
        from nanollm.workshop import blocks, resident

        with (
            blocks.Guard(
                mib=76 * 1024 if a.resident else 3840,
                reserve=8_000_000_000 if a.resident else 6_000_000_000,
                local=a.guard_service,
            ) as check,
            ThreadPoolExecutor(a.workers) as pool,
        ):
            load = resident.Resident if a.resident else blocks.Weights
            model = load(backbone.checkpoint("gpt-oss"))
            episodes.run(
                a.training,
                a.root,
                net=model,
                codec=text.Encoding("gpt-oss"),
                check=check,
                reserve=a.reserve_gb,
                pool=None if verify else pool,
                recompute=verify,
                limit=count,
            )
            print(blocks.stats())


if __name__ == "__main__":
    main()
