"""List each previously untrained trade for the gear with one failed release."""

import argparse

from nanollm.workshop import return_exchange as study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("record", "verify", "check"))
    cli.add_argument("--reserve-gb", type=float, default=10)
    args = cli.parse_args()
    if args.stage == "check":
        print(len(study.frozen(study.digest(study.PLAN))["children"]))
    else:
        study.publish(args.stage == "verify", args.reserve_gb)


if __name__ == "__main__":
    main()
