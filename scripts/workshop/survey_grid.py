"""Check the two survey nominees before requesting additional direct launches."""

import argparse

from atompile import survey_grid as g
from atompile.fetch import digest
from nanollm.workshop import survey_contact as contact
from nanollm.workshop.indexed_fields import write_once


def decide(pin):
    doc = g.d.read(g.earlier.OUT, pin)
    stamp, study = contact.prepare(doc["finalists"], False)
    data = g.d.read(g.earlier.TAPE, doc["archive"], g.earlier.LIMIT, packed=True)
    fresh = dict(**contact.evaluate(stamp, study, data, doc["prior"]), archive=doc["archive"])
    if g.d.encode(fresh) != g.d.encode(doc):
        raise ValueError("Cannot reproduce the direct two-step measurements")
    return g.plan(doc, pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "review"))
    parser.add_argument("--survey", required=True, help="SHA-256 of the Survey Contact report")
    args = parser.parse_args()
    check = args.phase == "review"
    if g.PLAN.is_symlink() or g.PLAN.exists() != check:
        parser.error("Supply a fresh plan path or review an existing decision")
    report = decide(args.survey)
    write_once(g.PLAN, g.d.encode(report), check)
    print(g.PLAN, digest(g.PLAN), report["launches"], report["qualified"], flush=True)


if __name__ == "__main__":
    main()
