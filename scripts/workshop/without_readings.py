"""Withhold simulation readings from the same two 120B policies before selection."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone, text
from nanollm.rival import league, repair
from nanollm.workshop import assess, cache, study
from nanollm.workshop import withhold as test


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("generate", "select", "test", "measure"))
    cli.add_argument("--root", type=Path, default=test.ROOT)
    cli.add_argument("--training", type=Path, default=study.ROOT)
    cli.add_argument("--reference", type=Path, default=assess.ROOT)
    cli.add_argument("--seal", type=Path, default=test.SEAL)
    cli.add_argument("--report", type=Path, default=test.REPORT)
    cli.add_argument("--reference-seal", type=Path, default=assess.SEAL)
    cli.add_argument("--sha256", help="Blind commitment SHA-256")
    cli.add_argument("--reference-sha256", help="Full repair commitment SHA-256")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--guard-service", action="store_true")
    cli.add_argument("--reserve-gb", type=float, default=10.0)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.workers not in range(1, 65) or not 1 <= args.reserve_gb <= 1.0e5:
        cli.error("Invalid workers or disk reserve")
    if bool(args.sha256) != (args.stage in ("test", "measure")) or bool(args.reference_sha256) != (
        args.stage == "measure"
    ):
        cli.error("Supply --sha256 for test and measure. Add --reference-sha256 for measure.")
    with league.lock(args.root, verify=args.verify), ThreadPoolExecutor(args.workers) as threads:
        pool = None if args.verify else threads
        if pool:
            cache.budget(args.root, args.reserve_gb, 200_000_000)
        if args.stage == "test":
            book = test.locked(args.seal, args.sha256)
            for i in range(len(book["builds"])):
                for label in repair.plan()["test"]["panels"]:
                    test.test_session(args.root, i, label, book, args.sha256, pool)
                print("Checked both panels through", i + 1, flush=True)
            return
        origin, factors = assess.preparation(
            args.training, load=args.stage == "generate" and not args.verify
        )
        if args.stage == "select":
            choice, _ = test.select(args.root, origin, pool)
            league.ensure(args.seal, choice, verify=args.verify)
            print(args.seal, digest(args.seal))
            return
        if args.stage == "measure":
            with league.lock(args.reference, verify=True):
                summary = test.measure(
                    args.root,
                    origin,
                    args.seal,
                    args.sha256,
                    args.reference,
                    args.reference_seal,
                    args.reference_sha256,
                )
            league.ensure(args.report, summary, verify=args.verify)
            print(summary["panels"]["transfer"]["observations_minus_blind"]["league"]["grade"])
            return

        def infer(respond=None):
            for indices in test.groups():
                test.answers(args.root, indices, origin, respond)
                print("Checked proposals through", indices[-1] + 1, flush=True)

        if args.verify:
            infer()
        else:
            from nanollm.workshop import blocks

            with blocks.Guard(mib=3840, reserve=6_000_000_000, local=args.guard_service) as check:
                net = blocks.Weights(backbone.checkpoint("gpt-oss"))
                infer(assess.decoder(net, text.Encoding("gpt-oss"), check, factors))
                print(blocks.stats())


if __name__ == "__main__":
    main()
