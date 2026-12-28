"""Select and compare permanent mountings from the steady motor and reference searches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanollm.rival import evaluation as ev
from nanollm.workshop import motor_game as game
from nanollm.workshop import motor_panels as panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "select", *game.PANELS, "measure"))
    parser.add_argument("--root", type=Path, default=panels.ROOT)
    parser.add_argument("--sha256")
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=3)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--contacts", action="store_true")
    parser.add_argument("--stop", type=int)
    a = parser.parse_args()
    if bool(a.sha256) != (a.stage not in ("validation", "select")):
        parser.error("Use the selection digest only for the three held-out panels and measure")
    if a.stage in ("select", "measure") and (a.stop is not None or a.contacts):
        parser.error(
            "Select or measure always uses full panels. Check contacts on individual panels."
        )
    if a.stage == "select":
        ev.publish(panels.SEAL, panels.selection(a.root), verify_only=a.verify)
        return
    if a.stage == "measure":
        data = panels.measure(a.root, a.sha256)
        ev.publish(panels.REPORT, data, verify_only=a.verify)
        print(data["primary"])
        return
    plan = (
        panels.validation()
        if a.stage == "validation"
        else panels.panel(a.stage, panels.locked(a.root, a.sha256))
    )
    with ThreadPoolExecutor(a.workers) as pool:
        found = panels.collect(
            a.root,
            plan,
            pool=None if a.verify else pool,
            reserve=a.reserve_gb,
            contacts=a.contacts,
            stop=a.stop,
        )
    if found:
        print(a.stage, found[0]["launches"], found[0]["receipts"])


if __name__ == "__main__":
    main()
