"""Enumerate all non-touching cuts, check the new gears and solve their spring systems."""

from __future__ import annotations

import argparse

from atompile.fetch import digest
from nanollm.workshop import four_cuts as study

if __package__:
    from . import trim_transfer as old
else:
    import trim_transfer as old


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("control", "record", "verify", "check"))
    p.add_argument("--plan")
    args = p.parse_args()
    if args.phase == "control":
        study.metadata()
        _, features = study.start()
        print(
            "codes", len(features["labels"]), "pairs checked", features["checked_against_exchange"]
        )
        print({k: len(v) for k, v in study.options(features).items()})
        return
    if args.phase == "check":
        if not args.plan:
            p.error("Specify --plan")
        doc = study.frozen(args.plan)
    else:
        repeat = args.phase == "verify"
        doc = study.build(repeat)
        old.op.write_once(study.PLAN, old.encode(doc), repeat)
    print(digest(study.PLAN), doc["summary"])


if __name__ == "__main__":
    main()
