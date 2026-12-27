"""Run or replay matched two-step repairs. Only 'fit --revision SHA' makes model calls."""

import argparse
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanollm.rival import league
from nanollm.rival import repair as r


def available(root, gb):
    if not math.isfinite(gb) or gb < 1 or shutil.disk_usage(root).free < gb * 10**9:
        raise ValueError("Insufficient disk reserve")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "select", "test", "measure"))
    cli.add_argument("--revision", help="Attest the local model revision for a new run")
    cli.add_argument("--root", type=Path, default=r.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--offset", type=int, default=0)
    cli.add_argument("--stop", type=int, default=r.size())
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--seal", type=Path, default=Path("reports/repairs-selection.json"))
    cli.add_argument("--sha256")
    cli.add_argument("--report", type=Path, default=Path("reports/repairs.json"))
    a = cli.parse_args()
    if not (1 <= a.workers <= 32 and 0 <= a.offset < a.stop <= r.size()):
        cli.error("Invalid worker count or session range")
    if a.stage in ("select", "measure") and (a.offset or a.stop != r.size()):
        cli.error("A partial analysis is not defined")
    if bool(a.revision) != (a.stage == "fit" and not a.verify):
        cli.error("Specify --revision only to query a local model")
    if bool(a.sha256) != (a.stage in ("test", "measure")):
        cli.error("Supply the selection SHA-256 only for test and measurement")
    if not a.verify:
        a.root.mkdir(parents=True, exist_ok=True)
        available(a.root, a.reserve_gb)
    if a.stage == "fit":

        def run(pool=None, responder=None):
            for i in range(a.offset, a.stop):
                if pool is not None:
                    available(a.root, a.reserve_gb)
                r.session(a.root, i, pool, responder)
                print("Completed session", i + 1, "of", r.size(), flush=True)

        if a.verify:
            run()
        else:
            with (
                league.lock(a.root, verify=False),
                r.local_client() as client,
                ThreadPoolExecutor(max_workers=a.workers) as pool,
            ):
                run(pool, r.Responder(client, a.revision))
        return

    from nanollm.rival import repair_results as study

    if a.stage == "select":
        print(study.seal(a.root, a.seal, verify=a.verify))
        return
    if a.stage == "measure":
        print(study.measure(a.root, a.seal, a.sha256, a.report, verify=a.verify))
        return
    study.test(
        a.root,
        a.seal,
        a.sha256,
        range(a.offset, a.stop),
        a.workers,
        verify=a.verify,
        reserve=a.reserve_gb,
    )


if __name__ == "__main__":
    main()
