"""Verify every saved frame and publish both mobile trajectories as a local dataset."""

import argparse
import json
from pathlib import Path

from atompile.fetch import atomic_json
from atompile.mobile import build

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("artifacts/examples"))
    p.add_argument("--root", type=Path, default=Path("runs/flexible"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/mobile"))
    p.add_argument("--report", type=Path, default=Path("reports/flexible.json"))
    p.add_argument("--config", type=Path, default=Path("configs/segment.json"))
    p.add_argument("--plans", nargs="+", help="Pilot only. Verify selected plans.")
    p.add_argument("--blocks", type=int, help="Pilot only. Verify up to this many 0.1 ps blocks.")
    args = p.parse_args()
    if (args.plans or args.blocks is not None) and (
        args.dest == p.get_default("dest") or args.report == p.get_default("report")
    ):
        p.error("Use separate pilot --dest and --report paths")
    result = build(
        args.source,
        args.root,
        args.dest,
        json.loads(args.config.read_bytes()),
        subset=args.plans,
        limit=args.blocks,
    )
    atomic_json(args.report, result)
    for key, meta in result["files"].items():
        print(key, meta["rows"], "rows")
    for name, values in result["contrast"]["left_minus_right"].items():
        print(name, "peak contact difference", values["peak_net_contact_nn"], "nN")
