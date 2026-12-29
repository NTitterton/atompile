"""Record and verify the budget lineup. Measure only the previously unrun starts."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import five_loads as f


def verify_panel(panel, root, seal, reserve, workers, verify):
    d = f.seal(seal)
    keys = list(f.jobs(panel))
    if not verify:
        root.mkdir(exist_ok=True, parents=True)
        f.budget(root, reserve, 20_000_000)
        (root / panel).mkdir(exist_ok=True)
    if root.is_symlink() or (root / panel).is_symlink():
        raise ValueError("Unexpected link")

    def run(k):
        return f.visit(root, k, d, reserve, verify)

    total = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, steps in enumerate(pool.map(run, keys), 1):
            total += steps
            if i % 8 == 0 or i == len(keys):
                print(
                    "checked" if verify else "measured",
                    panel,
                    i,
                    "of",
                    len(keys),
                    "groups",
                    8 * i,
                    "starts",
                    total,
                    "steps",
                    flush=True,
                )
    names = {Path(f.filename(key)).name for key in keys}
    if {p.name for p in (root / panel).iterdir() if p.name.endswith(".json.gz")} != names:
        raise ValueError("Different set of starts")
    print(panel, "complete", len(names), total, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", *f.settings()["panels"]))
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--root", type=Path, default=f.ROOT)
    p.add_argument("--seal")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.stage == "plan":
        if a.seal:
            p.error("Use --seal only for motion runs")
        doc = f.plan()
        if a.verify:
            if doc != json.loads(f.DRAWINGS.read_bytes()):
                raise ValueError("Wrong lineup")
        else:
            with f.DRAWINGS.open("x", encoding="utf-8") as out:
                json.dump(doc, out, allow_nan=False, indent=2)
                out.write("\n")
        print(digest(f.DRAWINGS), doc["new"], doc["reused"], doc["replays"])
    else:
        if not a.seal:
            p.error("Supply a trusted SHA-256 for the lineup")
        verify_panel(a.stage, a.root, a.seal, a.reserve_gb, a.workers, a.verify)


if __name__ == "__main__":
    main()
