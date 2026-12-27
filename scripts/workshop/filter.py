"""Match the original training path with two different masks on mechanical tokens."""

import argparse
from pathlib import Path

from nanollm.posttrain import backbone, text
from nanollm.rival import game, league
from nanollm.workshop import cache, credit, filtered, study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=study.ROOT)
    p.add_argument("--out", type=Path, default=credit.ROOT)
    p.add_argument("--rivals", type=Path, default=game.RUNS)
    p.add_argument("--arm", choices=credit.NAMES[:2])
    p.add_argument("--verify", action="store_true")
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10.0)
    a = p.parse_args()
    arms = [a.arm] if a.arm else credit.NAMES[:2]
    record = filtered.masks()
    with league.lock(a.out, verify=a.verify), league.lock(a.training / "supervised", verify=True):
        if a.verify:
            for arm in arms:
                print(arm, filtered.chosen(a.training, a.out, arm))
            return

        from nanollm.workshop import blocks

        codec = text.Encoding("gpt-oss")
        cache.budget(a.out, a.reserve_gb, 128_000_000)
        with league.lock(a.training / "cache", verify=True):
            data = filtered.inputs(a.training, a.rivals, codec, record)
            with blocks.Guard(mib=3840, reserve=6_000_000_000, local=a.guard_service) as check:
                net = blocks.Weights(backbone.checkpoint("gpt-oss"))
                for arm in arms:
                    filtered.fit(a.training, a.out, arm, net, codec, data, record, check)
                    print(arm, filtered.chosen(a.training, a.out, arm), blocks.stats(), flush=True)


if __name__ == "__main__":
    main()
