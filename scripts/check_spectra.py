"""Verify PubChemQC orbital energy units and benchmark one cross-method correction."""

import argparse
from pathlib import Path

from atompile.cli import DATA, RAW, ROOT
from atompile.fetch import atomic_json
from atompile.spectra import calibration, verify

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--work", type=Path, default=ROOT / "built")
    p.add_argument("--present", action="store_true")
    p.add_argument("--pairs", type=Path)
    p.add_argument("--report", type=Path, default=Path("reports/spectra.json"))
    args = p.parse_args()
    meta = verify(args.data, args.raw, args.work, allow_partial=args.present)
    print(meta["sources"])
    if args.pairs:
        if any(entry["outside_grid"] for entry in meta["sources"].values()):
            raise ValueError("Inspect mixed units before comparing gaps")
        meta["gap_transfer"] = calibration(args.pairs)
        print(meta["gap_transfer"]["scores"]["test"])
    atomic_json(args.report, meta)
