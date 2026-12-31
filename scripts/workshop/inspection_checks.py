"""Recheck the same proposals for one inspection using shorter timesteps and direct forces."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import inspection_checks as r


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("fields", "direct"))
    p.add_argument(
        "phase", choices=(*r.m.PHASES, "record", "verify", "check", "controls", "replay")
    )
    p.add_argument("--root", type=Path)
    p.add_argument("--fields", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--picks")
    p.add_argument("--refinement")
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.phase in ("controls", "replay"):
        if a.kind != "direct":
            p.error("The controls are single direct launches")
        r.control(a.phase == "controls")
        return
    if not a.picks or (a.root is None and a.phase != "check"):
        p.error("Provide the sealed choices and a work directory")
    run = a.phase in r.m.PHASES
    direct = a.kind == "direct"
    if (direct and not run) != bool(a.refinement) or (run and not direct) != bool(a.fields):
        p.error(
            "Give the field cache only for measuring fields and the finer result only for grading direct trials"
        )
    if run:
        r.measure(a)
    else:
        r.archive(a)


if __name__ == "__main__":
    main()
