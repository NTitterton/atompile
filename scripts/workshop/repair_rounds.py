"""Evaluate all three rounds of the centered repair comparison."""

from argparse import ArgumentParser

from nanollm.workshop import repair_rounds as rounds


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--last", required=True)
    parser.add_argument("--reserve-gb", type=float, default=10)
    a = parser.parse_args()
    rounds.archive(a.plan, a.last, verify=a.mode == "verify", reserve=a.reserve_gb)


if __name__ == "__main__":
    main()
