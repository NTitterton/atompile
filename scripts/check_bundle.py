"""Offline consumer checks for the matched private model and data snapshots."""

import argparse
import os
from pathlib import Path

from check_release import validate

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path("artifacts/snapshots/v1"))
    p.add_argument("--report", type=Path, default=Path("reports/v1.json"))
    p.add_argument("--recordings", type=Path)
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    validate(args.root / "atompile")
    from atompile.fetch import atomic_json
    from nanollm.posttrain.bundle import summarize

    summary = summarize(args.root, args.recordings)
    atomic_json(args.report, summary)
    print("Dataset", summary["dataset"]["sha256"])
    for name, model in summary["models"].items():
        print(name, model["sha256"], model["selected"])
