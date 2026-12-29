"""Measure and check both halves of the turn with the original full atomic geometries."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import angle_validation as v


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("measure", "pack", "grade"))
    p.add_argument("--root", type=Path, default=v.ROOT)
    p.add_argument("--choices", required=True)
    p.add_argument("--proof")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reserve-gb", type=float, default=10)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if bool(a.proof) != (a.phase == "grade"):
        p.error("Supply a completed validation digest only when grading")
    if a.phase == "measure":
        v.run(a.root, a.choices, a.workers, a.verify, a.reserve_gb)
    elif a.phase == "pack":
        v.pack(a.root, a.choices, a.verify, a.reserve_gb)
    else:
        v.a.m.f.budget(v.OUT.parent, a.reserve_gb, 2_000_000)
        v.search.s.record(v.OUT, v.grade(a.choices, a.proof), a.verify)


if __name__ == "__main__":
    main()
