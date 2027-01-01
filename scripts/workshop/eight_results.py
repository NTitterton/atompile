"""Report every Eight Moves comparison before selecting candidates for direct contact."""

from __future__ import annotations

import argparse

from atompile import eight_results as scores
from atompile.fetch import digest
from nanollm.workshop import eight_fields as run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "verify", "check"))
    parser.add_argument("--picks")
    parser.add_argument("--coarse")
    parser.add_argument("--fine")
    parser.add_argument("--sha256")
    parser.add_argument("--reserve-gb", type=float, default=10)
    a = parser.parse_args()
    target = scores.e.RESULTS
    if a.phase == "check":
        if not a.sha256:
            parser.error("Specify --sha256")
        pin = a.sha256
    else:
        if not (a.picks and a.coarse and a.fine):
            parser.error("Specify the input and trial pins")
        new = a.phase == "record"
        if target.is_symlink() or target.exists() == new:
            parser.error("Record fresh results or verify existing scores")
        if new:
            run.search.m.f.budget(target.parent, a.reserve_gb, scores.d.LIMIT)
        doc = scores.build(a.picks, a.coarse, a.fine)
        body = scores.d.encode(doc)
        if len(body) > scores.d.LIMIT:
            raise ValueError("Oversized report")
        run.search.src.write_once(target, body, not new)
        pin = digest(target)
    doc = scores.locked(pin, deep=True)
    primary = doc["contrasts"]["local"]
    print(target, pin, primary["gap"], primary["limits"], doc["success"], doc["direct"], flush=True)


if __name__ == "__main__":
    main()
