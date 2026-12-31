"""Record new starting reports, then evaluate alternatives after submitting all repairs."""

from __future__ import annotations

import argparse
from pathlib import Path

from nanollm.workshop import protected_trials as t

s = t.s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("draw", "validate", *t.PHASES, "record", "verify", "check"))
    p.add_argument("--split", choices=tuple(s.OUT), default="initial")
    p.add_argument("--plan")
    p.add_argument("--picks")
    p.add_argument("--root", type=Path, default=Path("runs/protected-starts"))
    p.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    a = p.parse_args()
    if a.phase not in t.PHASES and (a.start is not None or a.end is not None):
        p.error("Partial blocks apply only to measurements")
    if a.phase in ("draw", "validate"):
        if a.plan or a.picks or a.split != "initial":
            p.error("No earlier picks or plan for drawing the split")
        t.prepare(a.phase == "validate")
        return
    if not a.plan or (a.split == "alternatives") != bool(a.picks):
        p.error("Provide the published plan, with the published picks at evaluation only")
    if a.phase in t.PHASES:
        a.start = s.BLOCKS.start if a.start is None else a.start
        a.end = s.BLOCKS.stop if a.end is None else a.end
        t.run(a)
    else:
        t.archive(a.split, a.plan, a.picks, a.phase, a.root, a.output_reserve_gb)


if __name__ == "__main__":
    main()
