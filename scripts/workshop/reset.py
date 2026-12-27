"""Evaluate the reset strategy and both earlier adapters on requests 96 to 191."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.mount_report import compare_lock
from nanollm.posttrain import backbone, text
from nanollm.rival import league, repair
from nanollm.workshop import assess, cache, episodes
from nanollm.workshop import reset_test as study
from nanollm.workshop.study import ROOT as ORIGINAL


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "select", "test", "measure"))
    p.add_argument("--training", type=Path, default=ORIGINAL)
    p.add_argument("--league", type=Path, default=episodes.ROOT / "league")
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--controls", type=Path, default=repair.ROOT)
    p.add_argument("--seal", type=Path, default=study.SEAL)
    p.add_argument("--report", type=Path, default=study.REPORT)
    p.add_argument("--sha256")
    p.add_argument("--control-sha256")
    p.add_argument("--workers", type=int, choices=range(1, 33), default=4)
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--verify", action="store_true")
    gpu = p.add_mutually_exclusive_group()
    gpu.add_argument("--guard-service", action="store_true")
    gpu.add_argument("--resident", action="store_true")
    a = p.parse_args()
    if bool(a.sha256) != (a.stage in ("test", "measure")) or bool(a.control_sha256) != (
        a.stage == "measure"
    ):
        p.error(
            "Test requires the original selection hash. Measure also requires the control hash."
        )
    cuda = a.stage == "fit" and not a.verify
    if not 1 <= a.reserve_gb <= 1e5 or not cuda and (a.guard_service or a.resident):
        p.error("Check disk reserve. Use GPU modes only to generate fresh proposals.")
    with league.lock(a.root, verify=a.verify), ThreadPoolExecutor(a.workers) as threads:
        pool = None if a.verify else threads
        if a.stage == "test":
            study.run_panel(a.root, a.seal, a.sha256, pool, a.reserve_gb)
            return
        origin, weights = study.prepare(a.training, a.league, load=cuda)
        if a.stage == "measure":
            data = study.measure(
                a.root, origin, a.seal, a.sha256, a.controls, study.CONTROL, a.control_sha256
            )
            if a.verify:
                compare_lock(json.loads(a.report.read_bytes()), data)
            else:
                league.ensure(a.report, data, verify=False)
            print(data["primary"])
            return
        if a.stage == "select":
            book, _ = study.selection(a.root, origin)
            league.ensure(a.seal, book, verify=a.verify)
            print(digest(a.seal))
            return

        def generate(respond=None):
            for indices in study.batches():
                if pool:
                    cache.budget(a.root, a.reserve_gb, 5_000_000)
                assess.repairs(a.root, indices, origin, pool, respond)
                print("Checked through", indices[-1], flush=True)

        if not cuda:
            generate()
            return
        from nanollm.workshop import blocks, resident

        loader = resident.Resident if a.resident else blocks.Weights
        with blocks.Guard(
            mib=76 * 1024 if a.resident else 3840,
            reserve=8_000_000_000 if a.resident else 6_000_000_000,
            local=a.guard_service,
        ) as check:
            model = loader(backbone.checkpoint("gpt-oss"))
            generate(assess.decoder(model, text.Encoding("gpt-oss"), check, weights))
            print(blocks.stats())


if __name__ == "__main__":
    main()
