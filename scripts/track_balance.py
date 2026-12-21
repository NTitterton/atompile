"""Fit, compare and audit the two-track power transmission design policies."""

import argparse
from pathlib import Path

from nanollm.gears import balance, balance_trials, response


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("learn", "replay", "direct", "verify", "portable"))
    p.add_argument("--plan", type=Path, default=balance.PLAN)
    p.add_argument("--root", type=Path, default=response.STUDY)
    p.add_argument("--report", type=Path, default=balance.REPORT)
    p.add_argument("--archive", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    a = p.parse_args()
    cfg = response.read(a.plan)
    if a.mode in ("learn", "replay"):
        if a.archive:
            p.error("The export contains direct measurements")
        balance.learn(a.root, cfg, verify=a.mode == "replay")
        return
    if a.mode == "portable":
        if not a.archive:
            p.error("Provide the compressed direct trials")
        report = response.read(a.report)
        if report["config"] != cfg:
            raise ValueError("Different trial plan")
        balance_trials.restore(a.archive, report)
    else:
        report = balance_trials.run(
            a.root, cfg, a.workers if a.mode == "direct" else 0, a.report, a.archive
        )
    print("Selection", report["selection"]["winners"])
    for name, m in report["test"]["results"].items():
        print(name, m["warm"])
    print(report["test"]["contrasts"]["league_minus_original"])


if __name__ == "__main__":
    main()
