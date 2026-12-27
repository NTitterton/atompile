"""Audit competitors, select one build per fit and launch reserved conditions."""

import argparse
import json
from pathlib import Path

from nanollm.rival import endurance
from nanollm.rival import evaluation as ev
from nanollm.rival import game as g


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("catalog", "select", *ev.STAGES))
    p.add_argument("--root", type=Path, default=g.RUNS)
    p.add_argument("--candidates", type=Path, default=ev.CANDIDATES)
    p.add_argument("--selection", type=Path, default=ev.SELECTION)
    p.add_argument("--sha256", help="Hash printed by select")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.stage == "catalog":
        result = ev.catalog(a.root / "training")
        ev.check_catalog(result)
        ev.publish(a.candidates, result, verify_only=a.verify)
    elif a.stage == "select":
        # Verify candidate provenance again, then use only validation outcomes.
        expected = ev.catalog(a.root / "training")
        if expected != json.loads(a.candidates.read_bytes()):
            raise ValueError("Unrelated candidates")
        ev.publish(a.selection, ev.selection(expected, a.root), verify_only=a.verify)
    else:
        spec = ev.open_release(a.stage, a.candidates, a.selection, a.sha256)
        endurance.assess(
            a.root,
            a.stage,
            spec,
            a.workers,
            verify_only=a.verify,
            offset=a.offset,
            stop=a.stop,
            reserve=a.reserve_gb,
        )


if __name__ == "__main__":
    main()
