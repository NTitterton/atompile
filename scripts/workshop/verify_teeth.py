"""Check static tooth submissions with full gears at all three registered resolutions."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from nanollm.workshop import tooth_scan as q


def measure(a, plan):
    root = a.root
    if root.is_symlink() or a.verify and not root.is_dir():
        raise ValueError("Missing or redirected working directory")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    q.m.f.budget(root, a.reserve_gb, 40_000_000)
    check = root / "REPEATED.json"
    if check.is_symlink() or a.record and check.exists():
        raise ValueError("Already repeated")
    q.write_once(root / "INPUTS.json", q.m.c.encode(q.header(plan)), a.verify)
    if a.verify and not (root / "PASS.json").is_file():
        raise ValueError("Missing first pass")
    jobs = q.jobs(plan)
    done = {}
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        active = [
            ex.submit(q.simulate, (root, name, step, a.verify, a.reserve_gb)) for name, step in jobs
        ]
        for f in as_completed(active):
            key, digest = f.result()
            done[key] = digest
            print("verified" if a.verify else "measured", len(done), "of", len(jobs), flush=True)
    q.write_once(root / "PASS.json", q.m.c.encode(done), a.verify)
    if a.verify:
        q.write_once(check, q.m.c.encode(done), False)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=q.ROOT)
    cli.add_argument("--summary", type=Path, default=q.REPORT)
    cli.add_argument("--readings", type=Path, default=q.RAW)
    cli.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    cli.add_argument("--reserve-gb", type=float, default=10)
    action = cli.add_mutually_exclusive_group(required=True)
    for which in ("record", "verify", "collect", "check"):
        action.add_argument("--" + which, action="store_true")
    a = cli.parse_args()
    plan = q.p.restore(q.PICK)
    if a.record or a.verify:
        measure(a, plan)
        return
    if a.collect:
        q.archive(plan, q.read_table(a.root, plan), a.summary, a.readings, a.reserve_gb)
    q.verify(plan, a.summary, a.readings)
    print("checked", q.p.digest(a.summary), q.p.digest(a.readings))


if __name__ == "__main__":
    main()
