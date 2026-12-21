"""Run, resume or independently recheck the preregistered sleeve crossover."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json
from nanollm import shaft_drift as drift
from nanollm import spin_transfer as spin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/shaft-drift"))
    parser.add_argument("--report", type=Path, default=Path("reports/shaft-drift.json"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--interval", type=int, nargs=2, metavar=("START", "STOP"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--export", type=Path)
    a = parser.parse_args()
    if a.workers < 1 or (a.verify or a.export) and a.interval:
        parser.error("Use a positive worker count and verify only the whole panel")
    plan = drift.prepare()
    data = spin.simulate_panel(a.root, plan, 0 if a.verify else a.workers, interval=a.interval)
    if a.interval:
        return
    summary = drift.summarize(plan, data)
    if a.verify:
        if summary != spin.read(a.report):
            raise ValueError("Drift results changed")
    else:
        atomic_json(a.report, summary)
    if a.export:
        from atompile.spindown import build

        build(a.export, plan, data, summary, followup=True)
    print(summary["primary"])


if __name__ == "__main__":
    main()
