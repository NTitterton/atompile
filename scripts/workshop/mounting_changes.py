"""Integrate six mounting combinations on the same numerical build as their endpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

from nanollm.rival import evaluation as ev
from nanollm.rival import league
from nanollm.workshop import mounting_changes as study
from nanollm.workshop import permanent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "run"])
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--parent", type=Path, default=permanent.ROOT)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    choices, base, new = study.specifications()
    if a.action == "plan":
        if a.verify:
            p.error("Verify a measured panel with run --verify")
        for label, b in choices.items():
            print(label, b.program, "measure" if b in new[1] else "reuse")
        print(
            len(base[2]), "installations", study.settings()["additional_launches"], "new launches"
        )
        return
    panel = permanent.directory(a.parent, "test")
    ev.read(panel, "test", base)
    target = league.restore(ev.record_path(panel / "test", 0))["run"]
    study.check_host(panel / "test", target)
    if not a.verify and target != league.identity():
        raise ValueError("Run this on the same host build as the endpoint trials")
    root = a.root / "panels"
    folder = root / "test"
    with league.lock(folder, verify=a.verify):
        study.check_host(folder, target, allow_missing=not a.verify)
        ev.assess(root, "test", new, a.workers, verify_only=a.verify, reserve=a.reserve_gb)
        ev.read(root, "test", new)
        study.check_host(folder, target)
    print("Verified all six mixtures")


if __name__ == "__main__":
    main()
