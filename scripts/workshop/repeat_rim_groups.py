"""Measure or recheck one range of Small Rim groups.

Supply disjoint ranges for simultaneous runs of the same phase. All
results go through small_rim_drive.visit. A final complete pass through
both phases must still check the inventories and compare every launch.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanollm.workshop import small_rim_drive as m


def segment(plan_hash, root, start, end, reserve, workers, phase):
    if phase not in m.STAGES:
        raise ValueError("Invalid phase")
    if root.is_symlink() or any((root / k).is_symlink() for k in m.STAGES):
        raise ValueError("Invalid launch storage")
    plan, stamp = m.identity(plan_hash, simulate=True)
    jobs = list(m.keys(plan["drawings"]))
    old = m.previous()
    if (
        len(jobs) * 8 != plan["launches"]
        or len(set(jobs)) != len(jobs)
        or len(old) * 8 != plan["prior_launches"]
        or not set(old) <= set(jobs)
    ):
        raise ValueError("Unexpected schedule")
    if not all(type(x) is int for x in (start, end, workers)) or not (
        0 <= start < end <= len(jobs) and 1 <= workers <= 16
    ):
        raise ValueError("Invalid group range or worker count")
    selected = jobs[start:end]
    if phase == "repeat":
        for key in selected:
            if key not in old:
                path = root / "measure" / m.name(key)
                if path.is_symlink() or not path.is_file():
                    raise ValueError("Incomplete first run in the selected range")
    (root / phase).mkdir(exist_ok=True, parents=True)
    m.f.budget(root, reserve, 90_000_000)

    def check(key):
        return m.visit(root, phase, key, stamp, reserve, old)

    count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, steps in enumerate(pool.map(check, selected), 1):
            count += steps
            if not i % 8 or i == len(selected):
                print(
                    "rechecked" if phase == "repeat" else "measured",
                    i,
                    "of",
                    len(selected),
                    "groups",
                    count,
                    "steps",
                    flush=True,
                )
    return count


def repeat(plan_hash, root, start, end, reserve, workers):
    return segment(plan_hash, root, start, end, reserve, workers, "repeat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True, help="First group, zero based")
    parser.add_argument("--end", type=int, required=True, help="First group to leave out")
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--phase", choices=m.STAGES, default="repeat")
    a = parser.parse_args()
    segment(a.plan, a.root, a.start, a.end, a.reserve_gb, a.workers, a.phase)


if __name__ == "__main__":
    main()
