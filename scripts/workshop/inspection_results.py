"""Grade and independently recount the locked repair and inspection choices."""

import argparse
import gzip
import json

from atompile import inspection_results as r
from atompile.fetch import digest
from nanollm.workshop import inspection_trials as trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("grade", "verify", "recount"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--picks", required=True)
    parser.add_argument("--alternatives", required=True)
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    verify = args.phase != "grade"
    if any(f.is_symlink() or f.exists() != verify for f in (r.FILE, r.DETAILS)):
        parser.error("Use grade to create new reports, verify or recount for existing files")
    if args.phase != "recount":
        obj, detail = r.study(args.plan, args.picks, args.alternatives)
        raw = r.c.write(detail)
        if len(raw) > r.LIMIT:
            raise ValueError("Oversized result payload")
        if not verify:
            trials.search.m.f.budget(r.FILE.parent, args.reserve_gb, 2 * r.LIMIT)
            trials.search.src.write_once(r.DETAILS, gzip.compress(raw, mtime=0), False)
        obj["archive"] = digest(r.DETAILS)
        if r.read_detail(obj["archive"]) != raw:
            parser.error("A recorded per-draft grade changed")
        r.reconstruct(obj, detail)
        trials.search.src.write_once(r.FILE, r.c.write(obj), verify)
    doc = json.loads(r.FILE.read_bytes())
    for file, pin, name in (
        (r.p.PLAN, args.plan, "plan"),
        (r.p.PICKS, args.picks, "picks"),
        (r.p.ALTS, args.alternatives, "alternatives"),
    ):
        if file.is_symlink() or digest(file) != pin or doc[name] != pin:
            parser.error("Different inputs to the grade")
    result = r.reconstruct(doc, json.loads(r.read_detail(doc["archive"])))
    print(r.FILE, digest(r.FILE), result)


if __name__ == "__main__":
    main()
