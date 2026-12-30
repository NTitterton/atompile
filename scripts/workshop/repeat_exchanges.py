"""Reproduce a finished range of Open Exchange while later parents are measured.

Ranges count from zero in the same descending menu-size order as the main
worker pool. Use disjoint ranges and finish these before the full repeat.
Only the full run can certify the finished inventory.
"""

import argparse
from pathlib import Path

from nanollm.workshop import exchange_jobs as j


def repeat(stage, root, inventory, choices, start, end, workers, reserve):
    if (
        stage not in j.q.PARTS
        or root.is_symlink()
        or any(type(i) is not int for i in (start, end, workers))
        or not (0 <= start < end and 1 <= workers <= 16)
    ):
        raise ValueError("Invalid stage, range or worker count")
    meta, tasks = j.requests(stage, inventory, choices)
    tag = j.q.fingerprint(meta)
    tasks.sort(key=lambda job: -len(job[1]["pairs"]))
    if end > len(tasks) or len({job[1]["parent"] for job in tasks}) != len(tasks):
        raise ValueError("Missing or repeated parents")
    folder = root / "forces" / stage
    for mode in ("record", "repeat"):
        if (folder / mode).resolve() != root.resolve() / "forces" / stage / mode:
            raise ValueError("Unsafe response folder")
    selected = tasks[start:end]
    for _, row, options in selected:
        path = j.filename(root, stage, "record", row)
        if not path.is_file():
            raise ValueError("First pass incomplete in the selected range")
        j.decode(j.raw_file(path), tag, row, options)
    j.generate(selected, tag, root, stage, "repeat", reserve, workers)
    for _, row, options in selected:
        first = j.raw_file(j.filename(root, stage, "record", row))
        second = j.raw_file(j.filename(root, stage, "repeat", row))
        if first != second:
            raise ValueError("Different repeat")
        j.decode(second, tag, row, options)
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=j.q.PARTS)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--choices")
    parser.add_argument("--root", type=Path, default=j.ROOT)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reserve-gb", type=float, default=10)
    opts = parser.parse_args()
    done = repeat(
        opts.stage,
        opts.root,
        opts.inventory,
        opts.choices,
        opts.start,
        opts.end,
        opts.workers,
        opts.reserve_gb,
    )
    print(opts.stage, "verified", done, "parents", opts.start, "through", opts.end - 1)


if __name__ == "__main__":
    main()
