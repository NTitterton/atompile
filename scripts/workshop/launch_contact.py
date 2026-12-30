"""Check the first test gear and the uniform example with direct two-shaft launches."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import launch_contact as contact


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("measure", "repeat", "record", "verify", "check"))
    cli.add_argument("--picks", required=True)
    cli.add_argument("--prior", required=True)
    cli.add_argument("--refinement")
    cli.add_argument("--root", type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 13), default=2)
    cli.add_argument("--reserve-gb", type=float, default=10)
    a = cli.parse_args()
    if a.phase != "check" and not a.root:
        cli.error("Specify --root to check the two independent integrations")
    if a.phase in contact.m.PHASES:
        if a.refinement:
            cli.error("Estimates are not needed for direct integrations")
        contact.run(a.phase, a.root, a.picks, a.prior, a.workers, a.reserve_gb)
    else:
        if not a.refinement:
            cli.error("Supply --refinement to compare measured and estimated launches")
        contact.archive(a.phase, a.root, a.picks, a.prior, a.refinement, a.reserve_gb)


if __name__ == "__main__":
    main()
