"""Compare the previously published forecasts with the signed measurements."""

import argparse
import json

from atompile import sign_results as study
from atompile.fetch import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("record", "check"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--picks", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()
    dest = study.p.REPORT
    check = args.stage == "check"
    if dest.is_symlink() or dest.exists() != check:
        parser.error("Record only new files or check existing reports")
    value = study.report(args.plan, args.picks, args.result)
    body = study.p.encode(value)
    if not check:
        with dest.open("xb") as f:
            f.write(body)
    if dest.read_bytes() != body:
        raise ValueError("Changed score report")
    print(
        digest(dest),
        json.dumps(
            {k: value["decision"]["players"][k]["brier"] for k in ("league", "logistic")},
            allow_nan=False,
        ),
    )


if __name__ == "__main__":
    main()
