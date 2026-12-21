"""Compare measured forces, displacement energies and directions on the capped fragments."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json
from atompile.force_eval import score

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("artifacts/atompile/contacts"))
    p.add_argument("--ensemble", type=Path, default=Path("runs/electrons/aimnet.json"))
    p.add_argument("--report", type=Path, default=Path("reports/fragment-forces.json"))
    a = p.parse_args()
    report, _ = score(a.folder, a.ensemble)
    atomic_json(a.report, report)
    for shell, results in report["shells"].items():
        print(shell, "native force component RMSE (eV/Å)")
        for name, values in results.items():
            print(name, values["native_force_ev_a"]["rmse"])
