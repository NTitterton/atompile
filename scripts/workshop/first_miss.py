"""Register proposed test orders, then score from the published adverse and passing loads."""

import argparse
import json

from atompile import first_miss as m
from atompile import miss_results as results
from atompile.fetch import digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("orders", "grade"))
    parser.add_argument("mode", choices=("record", "check"))
    for name in ("schedule", "forces", "scores"):
        parser.add_argument("--" + name)
    args = parser.parse_args(argv)
    inputs = (args.schedule, args.forces, args.scores)
    check = args.mode == "check"
    ordering = args.task == "orders"
    dest = m.ORDERS if ordering else m.REPORT
    if (ordering and any(inputs)) or (not ordering and not all(inputs)):
        parser.error("Supply --schedule, --forces and --scores only for grade")
    if dest.is_symlink() or dest.exists() != check:
        parser.error("Write only new reports or check an existing report")
    if ordering:
        _, report = m.primary()
        summary = {
            k: report["comparisons"][k] for k in ("league", "base", "logistic", "cuts-ranks")
        }
    else:
        report = results.grade(*inputs)
        summary = {k: report[k]["effect"] for k in ("study", "valid_only")}
    raw = m.p.encode(report)
    if not check:
        with dest.open("xb") as f:
            f.write(raw)
    if dest.read_bytes() != raw:
        raise ValueError("Report no longer reproduces")
    print(digest(dest), json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
