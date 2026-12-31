"""Record a post-fit diagnostic from frozen predictions, or grade it after the main comparison."""

import argparse

from atompile import repair_centering as diagnostic
from atompile import repair_diagnostic as scoring
from atompile.fetch import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("submit", "validate", "record", "verify"))
    p.add_argument("--proposals")
    p.add_argument("--reference")
    a = p.parse_args()
    report = a.action in ("record", "verify")
    fresh = a.action in ("submit", "record")
    out = diagnostic.OUT if report else diagnostic.PLAN
    if report != bool(a.proposals) or report != bool(a.reference):
        p.error("Provide both published digests for grading only")
    if out.is_symlink() or out.exists() == fresh:
        p.error("Use a fresh output path or verify an existing file")
    data = scoring.score(a.proposals, a.reference) if report else diagnostic.submission()[0]
    raw = diagnostic.grade.encode(data)
    if fresh:
        with out.open("xb") as f:
            f.write(raw)
    if out.read_bytes() != raw:
        raise ValueError("Different centering result")
    print(out, digest(out))
    if report:
        for k in ("neighbors", "observed-league-original", "observed-league-centered", "available"):
            print(k, data["methods"][k]["gain"])
    else:
        for k, d in data["cases"]["observed"].items():
            print(k, d["switches"], d["centered"]["departures"])


if __name__ == "__main__":
    main()
