"""Run or replay one search under steady torque, including the frozen first round."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone, text
from nanollm.rival import league
from nanollm.workshop import motor_game as g
from nanollm.workshop import motor_play as play
from nanollm.workshop import study, supervised


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=g.ARMS)
    parser.add_argument("--root", type=Path, default=g.ROOT)
    parser.add_argument("--training", type=Path, default=study.ROOT)
    parser.add_argument("--rounds", type=int, choices=range(1, 25))
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=3)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--portable", action="store_true", help="Check public records without optimizer states"
    )
    parser.add_argument(
        "--contacts", action="store_true", help="Direct contact checks at every retained pose"
    )
    parser.add_argument(
        "--tokens", action="store_true", help="Also re-tokenize all prompts during verification"
    )
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--report", type=Path)
    a = parser.parse_args()
    language = a.arm != "known" and not a.verify
    cuda = language and (a.arm != "frozen" or a.rounds != 1)
    if (a.portable or a.tokens) and not a.verify or a.guard_service and not cuda:
        parser.error(
            "Use portable or token checks with --verify and the service guard only with live sampling"
        )
    if not 1 <= a.reserve_gb <= 100000 or a.root.resolve() in (
        a.training.resolve(),
        (a.training / "league").resolve(),
    ):
        parser.error("Check the output and disk reserve")
    with ExitStack() as stack:
        inputs = {}
        if a.arm == "frozen":
            stack.enter_context(league.lock(a.root / "motor", verify=True))
        stack.enter_context(league.lock(a.root / a.arm, verify=a.verify))
        if language:
            src = a.training / "supervised"
            stack.enter_context(league.lock(src, verify=True))
            inputs["anchor"] = supervised.chosen(src)
        if not a.verify or a.tokens:
            inputs["codec"] = text.Encoding("gpt-oss")
        if not a.verify:
            inputs["pool"] = stack.enter_context(ThreadPoolExecutor(a.workers))
        if cuda:
            from nanollm.workshop import blocks

            inputs["check"] = stack.enter_context(
                blocks.Guard(mib=3840, reserve=6_000_000_000, local=a.guard_service)
            )
            inputs["net"] = blocks.Weights(backbone.checkpoint("gpt-oss"))
        result = play.run(
            a.arm,
            a.root,
            **inputs,
            limit=a.rounds,
            reserve=a.reserve_gb,
            portable=a.portable,
            contacts=a.contacts,
        )
        if result:
            path = a.report or g.report(a.arm)
            league.ensure(path, result, verify=a.verify)
            print(a.arm, result["launches"], digest(path))
        if cuda:
            print(blocks.stats())


if __name__ == "__main__":
    main()
