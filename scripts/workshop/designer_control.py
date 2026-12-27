"""Search with a frozen language model, or run the matched mutation controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone, text
from nanollm.rival import league
from nanollm.workshop import designer_control as experiment
from nanollm.workshop import study, supervised


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=experiment.ARMS)
    p.add_argument("--root", type=Path, default=experiment.ROOT)
    p.add_argument("--reference", type=Path, default=experiment.REFERENCE)
    p.add_argument("--supervised", type=Path, default=study.ROOT / "supervised")
    p.add_argument("--rounds", type=int)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not 1 <= a.workers <= 32 or not 1 <= a.reserve_gb <= 1e5:
        p.error("Choose one to 32 threads and a positive disk reserve")

    def work(**kwargs):
        return experiment.run(
            a.arm, a.root, a.reference, limit=a.rounds, reserve=a.reserve_gb, **kwargs
        )

    with league.lock(a.root / a.arm, verify=a.verify):
        if a.verify:
            result = work()
        else:
            with ThreadPoolExecutor(a.workers) as pool:
                if a.arm != "frozen":
                    result = work(pool=pool, codec=text.Encoding("gpt-oss"))
                elif a.rounds == 1:
                    result = work(pool=pool)
                else:
                    from nanollm.workshop import blocks

                    with (
                        league.lock(a.supervised, verify=True),
                        blocks.Guard(
                            mib=3840, reserve=6_000_000_000, local=a.guard_service
                        ) as check,
                    ):
                        result = work(
                            pool=pool,
                            net=blocks.Weights(backbone.checkpoint("gpt-oss")),
                            codec=text.Encoding("gpt-oss"),
                            check=check,
                            anchor=supervised.chosen(a.supervised),
                        )
        if result is not None:
            path = experiment.output(a.arm)
            league.ensure(path, result, verify=a.verify)
            print(path, digest(path), result["launches"], "launches")
        else:
            print("Partial", a.arm, a.rounds)


if __name__ == "__main__":
    main()
