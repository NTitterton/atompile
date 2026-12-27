"""Rebuild the validation lock, then grade the reserved and sensitivity panels."""

import argparse
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import evaluation as ev
from nanollm.rival import game as g
from nanollm.rival import results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=g.RUNS)
    p.add_argument("--candidates", type=Path, default=ev.CANDIDATES)
    p.add_argument("--selection", type=Path, default=ev.SELECTION)
    p.add_argument("--output", type=Path, default=results.REPORT)
    p.add_argument("--sha256", required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if digest(a.selection) != a.sha256:
        raise ValueError("Wrong selection")
    pool = json.loads(a.candidates.read_bytes())
    seal = json.loads(a.selection.read_bytes())
    if pool != ev.catalog(a.root / "training"):
        raise ValueError("Different training candidates")
    compare_lock(seal, ev.selection(pool, a.root))
    result = results.result(a.root, pool, seal)
    ev.publish(a.output, result, verify_only=a.verify)
    print(result["primary"])


if __name__ == "__main__":
    main()
