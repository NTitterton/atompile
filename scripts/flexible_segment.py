"""Run mobile atom dynamics for the predefined local impact interval."""

import argparse
import json
from pathlib import Path

from nanollm.gears.segment_run import Plan, run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("design")
    p.add_argument("plans", nargs="+")
    p.add_argument("--config", type=Path, default=Path("configs/segment.json"))
    p.add_argument("--dest", type=Path, default=Path("runs/flexible"))
    p.add_argument("--source", type=Path, default=Path("artifacts/examples"))
    p.add_argument("--blocks", type=int)
    args = p.parse_args()
    cfg = json.loads(args.config.read_bytes())
    if args.design not in cfg["pairs"]:
        p.error("Unknown pair")
    plans = {row["name"]: Plan(**row) for row in cfg["plans"]}
    folder = args.dest / args.design
    data = json.loads((folder / "relaxed.json").read_bytes())
    if data["recipe"]["start_ps"] != cfg["start_ps"]:
        raise ValueError("Wrong interval")
    for name in args.plans:
        final = run(args.source / args.design, folder, plans[name], limit=args.blocks)
        if final is None:
            print("Paused after requested number of blocks")
            break
        print(name, final.step, "complete", flush=True)
