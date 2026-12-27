"""Evaluate two GPT-OSS edits and lock the deployments before full-resolution testing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone, text
from nanollm.rival import league, repair
from nanollm.workshop import assess, cache, compare, study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "select", "test", "measure"))
    cli.add_argument("--training", type=Path, default=study.ROOT)
    cli.add_argument("--root", type=Path, default=assess.ROOT)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--offset", type=int, default=0)
    cli.add_argument("--stop", type=int, default=assess.cfg()["sessions"])
    cli.add_argument("--verify", action="store_true")
    cli.add_argument(
        "--regenerate", action="store_true", help="During fit --verify, rerun each CUDA generation"
    )
    cli.add_argument("--guard-service", action="store_true")
    cli.add_argument("--seal", type=Path, default=assess.SEAL)
    cli.add_argument("--sha256")
    cli.add_argument("--controls", type=Path, default=repair.ROOT)
    cli.add_argument("--control-seal", type=Path, default=Path("reports/repairs-selection.json"))
    cli.add_argument("--control-sha256")
    cli.add_argument("--report", type=Path, default=compare.REPORT)
    a = cli.parse_args()
    if a.workers not in range(1, 65) or not 0 <= a.offset < a.stop <= assess.cfg()["sessions"]:
        cli.error("Invalid thread count or session range")
    if a.stage in ("select", "measure") and (a.offset or a.stop != assess.cfg()["sessions"]):
        cli.error("Partial selection or analysis would be invalid")
    if a.regenerate and not (a.stage == "fit" and a.verify):
        cli.error("Use --regenerate with fit --verify")
    if bool(a.sha256) != (a.stage in ("test", "measure")) or bool(a.control_sha256) != (
        a.stage == "measure"
    ):
        cli.error("Use --sha256 with test and measure. Add --control-sha256 for measure.")
    cuda = a.stage == "fit" and (not a.verify or a.regenerate)
    with league.lock(a.root, verify=a.verify), ThreadPoolExecutor(a.workers) as threads:
        pool = None if a.verify else threads
        if a.stage == "test":
            assess.run_panel(a.root, a.seal, a.sha256, range(a.offset, a.stop), pool, a.reserve_gb)
            return
        origin, factors = assess.preparation(a.training, load=cuda)
        if a.stage == "measure":
            print(
                compare.measure(
                    a.root,
                    origin,
                    a.seal,
                    a.sha256,
                    a.controls,
                    a.control_seal,
                    a.control_sha256,
                    a.report,
                    verify=a.verify,
                )
            )
            return
        if a.stage == "select":
            decision, _ = assess.select(a.root, origin)
            league.ensure(a.seal, decision, verify=a.verify)
            print(digest(a.seal))
            return

        def fit(respond=None):
            for indices in assess.batches(a.offset, a.stop):
                if pool:
                    cache.budget(a.root, a.reserve_gb, 5_000_000)
                assess.repairs(a.root, indices, origin, pool, respond, recompute=a.regenerate)
                print("Checked sessions through", indices[-1] + 1, flush=True)

        if not cuda:
            fit()
            return
        from nanollm.workshop import blocks

        with blocks.Guard(mib=3840, reserve=6_000_000_000, local=a.guard_service) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss"))
            fit(assess.decoder(net, text.Encoding("gpt-oss"), check, factors))
            print(blocks.stats())


if __name__ == "__main__":
    main()
