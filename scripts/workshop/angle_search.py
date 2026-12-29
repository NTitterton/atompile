"""Measure the even angles only, then select all candidate drawings."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import angle_search as u


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("survey", "pack", "choose"))
    p.add_argument("--root", type=Path, default=u.ROOT)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--library")
    p.add_argument("--reserve-gb", type=float, default=10)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if (a.action == "choose") != bool(a.library):
        p.error("A pinned survey is needed only to choose the gear codes")
    u.config()
    if a.action == "survey":
        u.measure(a.root, a.workers, a.verify, a.reserve_gb)
    elif a.action == "pack":
        u.export(a.root, a.verify, a.reserve_gb)
    else:
        u.a.m.f.budget(u.PICKS.parent, a.reserve_gb, 2_000_000)
        u.s.record(u.PICKS, u.select(a.library, a.verify), a.verify)
        u.picks(u.digest(u.PICKS))


if __name__ == "__main__":
    main()
