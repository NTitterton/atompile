"""Verify the selected epoch and build one private Hugging Face adapter folder."""

import argparse
import json
from pathlib import Path

from nanollm.posttrain.publication import package, verify

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kind", choices=["placement", "assembly", "force", "revision", "library", "motor"]
    )
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--dest", type=Path)
    parser.add_argument(
        "--forward", type=Path, help="Include the paired predictions from check_adapter.py"
    )
    parser.add_argument(
        "--trial",
        type=Path,
        help="Include the original paired trial receipts in the placement snapshot",
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    assembly = args.kind in {"assembly", "library", "motor"}
    name = "nanollm" if args.kind == "placement" else "nanollm-" + args.kind
    dest = args.dest or Path("artifacts/snapshots/v1") / name
    if args.check_only:
        result = verify(dest)
        if result["task"] != args.kind:
            parser.error("Wrong model for this task")
    else:
        defaults = {
            "assembly": "runs/synthesis",
            "placement": "runs/continuation/gpt-oss",
            "force": "runs/direction",
            "revision": "runs/revision",
            "library": "runs/library",
            "motor": "runs/motor-policy",
        }
        run = args.run or Path(defaults[args.kind])
        family = "alternatives" if args.kind == "motor" else "models"
        source = args.artifact or Path("artifacts") / family / name
        meta = json.loads(
            (source / ("assembly.json" if assembly else "designer.json")).read_bytes()
        )
        if ("archive" in meta["choice"]) != (args.kind in {"library", "motor"}):
            parser.error("Wrong whole-program adapter")
        if ("archive" in meta["choice"] and "plan" in meta["choice"].get("tables", {})) != (
            args.kind == "motor"
        ):
            parser.error("Wrong motor constraint")
        if (meta["choice"].get("format") == "local-force-v1") != (args.kind == "force"):
            parser.error("Wrong adapter for the task")
        if (meta["choice"].get("format") == "drive-revision-v1") != (args.kind == "revision"):
            parser.error("Wrong revision policy")
        result = package(
            source,
            run,
            dest,
            assembly=assembly,
            forward=args.forward,
            trial=args.trial,
        )
    print(json.dumps(result, indent=2))
