"""Grade all Regrow trajectories from frozen public records without a simulator."""

from __future__ import annotations

import argparse
from pathlib import Path

if __package__:
    from . import check_regrow as proof
else:
    import check_regrow as proof

r = proof.r
scoring = proof.experiment.results


def report(args):
    study, loads = proof.approved(args)
    if r.AUDIT.is_symlink() or proof.c.digest(r.AUDIT) != args.audit:
        raise ValueError("Expected a complete state audit")
    data = r.read(r.AUDIT)
    if r.c.encode(data) != r.c.encode(proof.record(args, loads, data["drawings"])):
        raise ValueError("Changed physical audit")
    return dict(
        version="regrow-grades-v1",
        choices=args.choices,
        replay=args.replay,
        loads=args.loads,
        audit=args.audit,
        script=proof.c.digest(Path(__file__)),
        **scoring.grade(study, loads["judgments"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    proof.experiment.identities(parser)
    parser.add_argument("--loads", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--out", type=Path, default=r.GRADE)
    args = parser.parse_args()
    proof.save(args, report(args))


if __name__ == "__main__":
    main()
