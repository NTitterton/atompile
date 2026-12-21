"""Check short-time spin retention at 4 nN in the sleeves selected by the frozen policies."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json
from nanollm import spin_transfer as spin

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/spin-transfer"))
    p.add_argument("--config", type=Path, default=Path("configs/spin-transfer.json"))
    p.add_argument("--report", type=Path, default=Path("reports/spin-transfer.json"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--interval",
        type=int,
        nargs=2,
        metavar=("START", "STOP"),
        help="Compute only the half-open interval of trajectory indices, omitting the report",
    )
    p.add_argument("--verify", action="store_true")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--export", type=Path)
    a = p.parse_args()
    if (
        a.workers < 1
        or a.prepare
        and (a.verify or a.export)
        or a.interval
        and (a.prepare or a.verify or a.export)
    ):
        p.error("Choose a positive worker count and a single run mode")
    plan = spin.prepare(spin.read(a.config))
    if a.prepare:
        path = a.root / "plan.json"
        if not path.exists():
            atomic_json(path, plan)
        if spin.read(path) != plan:
            raise ValueError("Different previous spin inputs")
        print(len(spin.cases(plan)), "distinct trajectories")
        raise SystemExit()
    results = spin.simulate(a.root, plan, 0 if a.verify else a.workers, interval=a.interval)
    if a.interval:
        raise SystemExit()
    report = spin.summarize(plan, results)
    if a.verify:
        if spin.read(a.report) != report:
            raise ValueError("Spin results changed")
    else:
        atomic_json(a.report, report)
    for k, v in report["policies"].items():
        print(k, round(v["tail_momentum_ratio"], 5), round(v["effective_turns"], 5))
    if a.export:
        from atompile.spindown import build

        build(a.export, plan, results, report)
