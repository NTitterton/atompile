"""Check a different relaxation path for the two members of the search study."""

import argparse
import json
from pathlib import Path

from nanollm.gears.interface import prepare

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("design")
    p.add_argument("--config", type=Path, default=Path("configs/segment-search.json"))
    p.add_argument("--source", type=Path, default=Path("artifacts/examples/tooth"))
    p.add_argument("--dest", type=Path, default=Path("runs/impact-open"))
    args = p.parse_args()
    cfg = json.loads(args.config.read_bytes())
    if args.design not in cfg["pairs"]:
        p.error("Unknown assembly")
    report = prepare(args.source / args.design, cfg["start_ps"], args.dest / args.design)
    print(args.design, report["converged"], report["after"], report["separation"]["final_contacts"])
    if not report["converged"]:
        raise SystemExit("No viable preparation")
