"""Compare model-guided and uniform assembly search with equal simulation budgets."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json
from nanollm.guided import study, summarize

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["all", "search", "test", "audit"])
    p.add_argument("--plan", type=Path, default=Path("configs/guided.json"))
    p.add_argument("--briefs", type=Path, default=Path("examples/briefs"))
    p.add_argument("--recordings", type=Path, default=Path("examples/recordings"))
    p.add_argument("--dest", type=Path, default=Path("runs/guided"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--report", type=Path, default=Path("reports/guided.json"))
    args = p.parse_args()
    stages = [args.stage] if args.stage in ("search", "audit") else [args.stage, "audit"]
    for stage in stages:
        records = study(args.plan, args.recordings, args.briefs, args.dest, args.workers, stage)
        if stage == "audit":
            report = summarize(records)
            atomic_json(args.report, report)
            for k, v in report["means"].items():
                print(k, {key: round(value, 5) for key, value in v.items()})
