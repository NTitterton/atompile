"""Nominate the bridge shortlists and a separate deterministic sample before measuring either."""

from __future__ import annotations

import argparse
import gzip

from atompile import bridge_search as plans
from atompile.fetch import digest

if __package__:
    from . import restored_paths as files
else:
    import restored_paths as files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "verify", "check"))
    parser.add_argument("--picks")
    parser.add_argument("--study")
    parser.add_argument("--players")
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    if args.phase == "check":
        if not args.picks:
            parser.error("Supply --picks for the pure ranking replay")
        doc = plans.verify(args.picks)
    else:
        from nanollm.workshop.bridge_search import inspect

        if not args.study or not args.players:
            parser.error("Supply --study and --players")
        verify = args.phase == "verify"
        if any(p.is_symlink() or p.exists() != verify for p in (plans.PICKS, plans.CLAIMS)):
            parser.error("Record a fresh set of votes or verify both files")
        if not verify:
            files.budget(plans.PICKS.parent, args.reserve_gb, plans.LIMIT + plans.VOTE_BYTES)
        doc, claims = plans.run(
            args.study, args.players, inspect, chunk=plans.RECHECK if verify else plans.CHUNK
        )
        data = plans.b.encode(claims)
        if len(data) > plans.LIMIT:
            raise ValueError("Large archive")
        if not verify:
            files.save(plans.CLAIMS, gzip.compress(data, compresslevel=5, mtime=0), plans.LIMIT)
        pin = digest(plans.CLAIMS)
        if plans.b.encode(plans.b.read(plans.CLAIMS, pin, plans.LIMIT, archive=True)) != data:
            raise ValueError("Different rankings")
        doc["archive"] = pin
        body = plans.b.encode(doc)
        if not verify:
            files.save(plans.PICKS, body, plans.VOTE_BYTES)
        if plans.PICKS.stat().st_size > plans.VOTE_BYTES or plans.PICKS.read_bytes() != body:
            raise ValueError("Changed search results")
        plans.load(digest(plans.PICKS))
    print(digest(plans.PICKS), doc["programs"], doc["to_solve"])
    for key, v in doc["by_carbon"].items():
        print(
            key,
            v["geometry_checked"],
            v["distinct_shortlist"],
            v["unique_first"],
            v["sample_overlap"],
        )


if __name__ == "__main__":
    main()
