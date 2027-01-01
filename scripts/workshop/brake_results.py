"""Score the registered ensembles using the two held-out five-brake measurement archives."""

import argparse

from atompile import brake_results as g
from atompile.fetch import digest
from nanollm.workshop.five_loads import budget
from nanollm.workshop.indexed_fields import write_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["record", "verify"])
    for name in ("tasks", "votes", "test", "rims"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    a = parser.parse_args()
    verify = a.phase == "verify"
    target = g.p.RESULTS
    if target.is_symlink() or target.exists() != verify:
        raise ValueError("Record on a fresh path or verify existing evaluation")
    result = g.grade(a.tasks, a.votes, a.test, a.rims)
    raw = g.d.encode(result)
    if len(raw) > g.d.LIMIT:
        raise ValueError("Oversized results")
    if not verify:
        budget(target.parent, a.reserve_gb, g.d.LIMIT)
    write_once(target, raw, verify)
    print(target, digest(target), result["primary"], result["sensitivity"]["range"], flush=True)


if __name__ == "__main__":
    main()
