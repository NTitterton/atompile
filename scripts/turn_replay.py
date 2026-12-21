"""Compare an independent rebuild of the 36 short tests against the fitting copy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import turn_store as store

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta


def compare(main, replay):
    a, b = (store.report(r, "short") for r in (main, replay))
    if any(a[k] != b[k] for k in ("protocol", "machines", "script", "arrays")):
        raise ValueError("Expected independent builds from the same experiment")
    if digest(main / "short.json") != digest(store.menu.REPORTS / "full-short.json"):
        raise ValueError("Different reference")
    result = {}
    for role in ta.ROLES:

        def recover(root, spec, role):
            table = store.load(root, role, "short", spec["roles"][role]["short"])
            ids = table["id"].to_pylist()
            return ids, ta.unpack("short", table, ids)

        ids, x = recover(main, a, role)
        other, y = recover(replay, b, role)
        if ids != other or any(not np.array_equal(x[k], y[k]) for k in ("passed", "delivery")):
            raise ValueError("Different short trial outcomes")
        v, w = x["league"], y["league"]
        gap = float(np.abs(v - w).max())
        switches = int(np.count_nonzero(v.argmax(-1) != w.argmax(-1)))
        rounded = int(np.count_nonzero(v.round(10).argmax(-1) != w.round(10).argmax(-1)))
        if gap > 1e-12 or switches or rounded:
            raise ValueError("Different short league decision or score")
        result[role] = dict(
            questions=len(ids),
            grades=x["delivery"].size,
            comparison_sha256=b["roles"][role]["short"]["sha256"],
            composite_differences=int((v != w).sum()),
            largest_change=gap,
            changed_moves=switches,
            changed_after_rounding=rounded,
        )
    return dict(
        reference=digest(main / "short.json"),
        comparison=digest(replay / "short.json"),
        grade_differences=0,
        roles=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("--reference", type=Path, default=store.CACHE)
    p.add_argument("--out", type=Path, default=store.menu.REPORTS / "full-replay.json")
    args = p.parse_args()
    report = compare(args.reference, args.comparison)
    store.menu.panel.source.write_once(args.out, report)
    print(sum(v["grades"] for v in report["roles"].values()), "grades")
