"""Recheck the same proposals for protected starts using shorter timesteps and direct forces."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import protected_checks as r


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("fields", "direct"))
    p.add_argument("phase", choices=(*r.m.PHASES, "record", "verify", "check"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fields", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--score", required=True)
    p.add_argument("--refinement")
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    run = a.phase in r.m.PHASES
    direct = a.kind == "direct"
    if (direct and not run) != bool(a.refinement) or (run and not direct) != bool(a.fields):
        p.error(
            "Give the field cache only for measuring fields and the finer result only for grading direct trials"
        )
    if run:
        args = (a.root, a.phase, a.workers, a.score, a.reserve_gb)
        if direct:
            r.measure_forces(*args)
        else:
            r.measure_fields(*args, a.fields)
    elif direct:
        r.archive_forces(a.phase, a.root, a.score, a.reserve_gb, a.refinement)
    else:
        r.archive_fields(a.phase, a.root, a.score, a.reserve_gb)


if __name__ == "__main__":
    main()
