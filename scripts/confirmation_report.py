"""Replay every held-out crossover measurement before scoring the fixed contrasts."""

import argparse
from pathlib import Path

from atompile import confirmation
from atompile.fetch import atomic_json
from nanollm.gears.mount_game import read

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/confirmation.json"))
    p.add_argument("--base", type=Path, default=Path("runs/tooth"))
    p.add_argument("--prior", type=Path, default=Path("runs/mount-game"))
    p.add_argument("--root", type=Path, default=Path("runs/confirmation"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/confirmation"))
    p.add_argument("--report", type=Path, default=Path("reports/confirmation.json"))
    a = p.parse_args()
    report = confirmation.build(a.base, a.prior, a.root, read(a.config), a.dest)
    atomic_json(a.report, report)
    for key in ("confirm", "refine", "long"):
        print(key, report[key]["contrasts"]["mix1_vs_trim_league"]["passed"])
