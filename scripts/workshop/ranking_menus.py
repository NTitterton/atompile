"""Assemble or check new Sectors questions without running the evaluation solver."""

import argparse
import gzip
import json
from pathlib import Path

from nanollm.workshop import ranking_menus as k


def create():
    parents, shapes, trades, _ = k.pool()
    data = []
    for parent in parents:
        data.append(k.make(parent, shapes, trades))
        if len(data) % 10 == 0 or len(data) == len(parents):
            print("menus", len(data), "of", len(parents), flush=True)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=k.PLAN)
    p.add_argument("--menus", type=Path, default=k.OFFERS)
    p.add_argument("--reserve-gb", type=float, default=10)
    op = p.add_mutually_exclusive_group(required=True)
    for name in ("record", "verify", "check"):
        op.add_argument("--" + name, action="store_true")
    a = p.parse_args()
    if a.report.resolve() == a.menus.resolve() or any(
        x.is_symlink() or x.exists() == a.record for x in (a.report, a.menus)
    ):
        p.error("Use new paths or check an existing pair")
    rows = k.q.read(a.menus) if a.check else create()
    rec = k.report(rows)
    raw = k.c.encode(rows)
    if len(raw) > k.q.LIMIT:
        raise ValueError("Oversized selection")
    if a.record:
        for dest in (a.report, a.menus):
            k.q.archive.runs.budget(dest.parent, a.reserve_gb, k.q.LIMIT + 1_000_000)
        with a.menus.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
        with a.report.open("x") as f:
            json.dump(rec, f, allow_nan=False, indent=2)
            f.write("\n")
    elif k.c.encode(k.read(a.report)) != k.c.encode(rec) or k.c.encode(k.q.read(a.menus)) != raw:
        raise ValueError("Changed ranked menus")
    print(k.digest(a.report))


if __name__ == "__main__":
    main()
