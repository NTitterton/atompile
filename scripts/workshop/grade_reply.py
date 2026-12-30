"""Grade Best Reply after both sets of frozen choices and the Load Feedback results."""

import argparse
from pathlib import Path

from nanollm.workshop import reply_results as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--record", action="store_true")
    p.add_argument("--choices", required=True)
    p.add_argument("--earlier", required=True)
    p.add_argument("--root", type=Path)
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    pin = study.grade(a.choices, a.earlier, a.root, a.verify, a.reserve_gb)
    print(study.OUT, pin, flush=True)


if __name__ == "__main__":
    main()
