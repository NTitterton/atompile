"""Verify a locked stress game and export the per-trial data and selected gear pairs."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json
from atompile.mounts import build
from nanollm.gears import mount_game, mount_report

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/mount-game.json"))
    p.add_argument("--prior", type=Path, default=Path("runs/tooth"))
    p.add_argument("--root", type=Path, default=Path("runs/mount-game"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/mount-game"))
    p.add_argument("--report", type=Path, default=Path("reports/mount-game.json"))
    p.add_argument("--examples", type=Path, default=Path("artifacts/examples/mount-game"))
    p.add_argument(
        "--export",
        nargs="+",
        default=["pure", "pure_uncut", "modal", "modal_uncut", "mean", "trim_league"],
    )
    args = p.parse_args()
    info = build(args.prior, args.root, args.dest, mount_game.read(args.config))
    atomic_json(args.report, info)
    for stage in mount_game.STAGES[1:]:
        for name, metrics in info[stage]["policies"].items():
            print(
                stage,
                name,
                "pass",
                round(metrics["stress_pass"], 4),
                "mean",
                round(metrics["stress_credit"], 4),
                "minimum",
                round(metrics["worst_group"], 4),
                "score",
                round(metrics["score"], 4),
            )
    mount_report.export(args.prior, args.root, args.examples, args.export)
