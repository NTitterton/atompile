"""Compare every final optimizer checkpoint against the same epoch's inference weights."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json
from nanollm.checkpoints import stages

FOLDERS = dict(
    placement="continuation/gpt-oss",
    assembly="synthesis",
    force="direction/gpt-oss",
    revision="revision/gpt-oss",
    library="library",
    motor="motor-policy",
)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", choices=tuple(FOLDERS), nargs="+", default=list(FOLDERS))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    results = {}
    for name in args.tasks:
        directory = args.runs / FOLDERS[name]
        results[name] = stages(directory)
        for phase, row in results[name].items():
            print(name, phase, row["updates"], "updates", row["parameters"], "parameters matched")
    if args.report:
        atomic_json(args.report, results)
