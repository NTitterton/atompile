"""Two greedy changes per method, followed by the same installation and a fresh one."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.mount_report import compare_lock
from nanollm.posttrain import backbone, text
from nanollm.rival import league, repair
from nanollm.workshop import assess, cache, credit, study
from nanollm.workshop import credit_test as test


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "select", "test", "measure"))
    p.add_argument("--training", type=Path, default=study.ROOT)
    p.add_argument("--filtered", type=Path, default=credit.ROOT)
    p.add_argument("--root", type=Path, default=test.ROOT)
    p.add_argument("--seal", type=Path, default=test.SEAL)
    p.add_argument("--report", type=Path, default=test.REPORT)
    p.add_argument("--sha256")
    p.add_argument("--reference-sha256")
    p.add_argument("--control-sha256")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--resident", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.workers not in range(1, 33) or not 1 <= a.reserve_gb <= 1e5:
        p.error("Invalid resource limits")
    if a.guard_service and a.resident:
        p.error("Use the resident mode only on a free GPU")
    if bool(a.sha256) != (a.stage in {"test", "measure"}) or any(
        bool(v) != (a.stage == "measure") for v in (a.control_sha256, a.reference_sha256)
    ):
        p.error("Test requires a choice digest. Measurement requires all three.")
    cuda = a.stage == "fit" and not a.verify
    with league.lock(a.root, verify=a.verify), ThreadPoolExecutor(a.workers) as threads:
        pool = None if a.verify else threads
        if a.stage == "test":
            book = test.locked(a.seal, a.sha256)
            test.test(a.root, a.sha256, book, range(assess.cfg()["sessions"]), pool, a.reserve_gb)
            return
        origin, factors = test.prepare(a.training, a.filtered, load=cuda)
        if a.stage == "select":
            lock, _ = test.selection(a.root, origin)
            league.ensure(a.seal, lock, verify=a.verify)
            print(digest(a.seal))
            return
        if a.stage == "measure":
            result = test.measure(
                (a.root, assess.ROOT, repair.ROOT),
                (a.sha256, a.reference_sha256, a.control_sha256),
                (a.seal, assess.SEAL, Path("reports/repairs-selection.json")),
                origin,
            )
            if a.verify:
                compare_lock(json.loads(a.report.read_bytes()), result)
            else:
                league.ensure(a.report, result, verify=False)
            print(result["primary"])
            return

        def fit(respond=None):
            for indices in assess.batches():
                if pool:
                    cache.budget(a.root, a.reserve_gb, 5_000_000)
                assess.repairs(a.root, indices, origin, pool, respond)
                print("Compared through", indices[-1] + 1, flush=True)

        if not cuda:
            fit()
            return
        from nanollm.workshop import blocks, resident

        model = resident.Resident if a.resident else blocks.Weights
        with blocks.Guard(
            mib=76 * 1024 if a.resident else 3840,
            reserve=8_000_000_000 if a.resident else 6_000_000_000,
            local=a.guard_service,
        ) as check:
            net = model(backbone.checkpoint("gpt-oss"))
            fit(assess.decoder(net, text.Encoding("gpt-oss"), check, factors))
            print(blocks.stats())


if __name__ == "__main__":
    main()
