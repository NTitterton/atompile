"""Replay both limits and all five settings for the rim survey winners."""

import argparse
from pathlib import Path

from nanollm.workshop import survey_contact as direct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(*direct.PHASES, "record", "verify", "check"))
    parser.add_argument("--finalists", required=True)
    parser.add_argument("--prior", help="Digest of the earlier direct comparison, for grading only")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--root", type=Path, default=Path("runs/survey-contact"))
    parser.add_argument("--reserve-gb", type=float, default=15.0)
    parser.add_argument("--output-reserve-gb", type=float, default=10.0)
    a = parser.parse_args()
    if bool(a.prior) == (a.phase in direct.PHASES):
        parser.error("Use --prior only for record, verify and check")
    if a.phase in direct.PHASES:
        direct.run(a.phase, a.finalists, a.root, a.workers, a.reserve_gb)
    else:
        direct.archive(a.phase, a.finalists, a.root, a.output_reserve_gb, a.prior)


if __name__ == "__main__":
    main()
