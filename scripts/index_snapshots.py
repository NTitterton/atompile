"""Tie the local adapters and all derived datasets to one verified AtomPile v1."""

import argparse
import json
from pathlib import Path

from atompile.fetch import atomic_json, digest
from atompile.integrity import ADAPTERS, EDITIONS, FORMAT, verify


def index(root, reports):
    bundle = reports / "v1.json"
    data = json.loads(bundle.read_bytes())
    if data["format"] != "nanollm-bundle-v1" or set(data["models"]) != set(ADAPTERS):
        raise ValueError("Run the complete seven-adapter bundle check first")
    parent = data["dataset"]["sha256"]
    entries = {"atompile": verify(root / "atompile", sha256=parent)}
    if entries["atompile"]["kind"] != "dataset" or "parent" in entries["atompile"]:
        raise ValueError("Expected the full parent dataset")
    for name in EDITIONS.values():
        report = json.loads((reports / f"{name}.json").read_bytes())
        result = verify(root / name, sha256=report["sha256"])
        if (
            result.get("edition") != name
            or result.get("parent") != parent
            or report.get("parent") != parent
            or result["bytes"] != report["bytes"]
        ):
            raise ValueError(f"Different parent or edition for {name}")
        entries[name] = result
    for task in ADAPTERS:
        name = "nanollm" if task == "placement" else f"nanollm-{task}"
        result = verify(root / name, sha256=data["models"][task]["sha256"])
        if result["kind"] != "adapter":
            raise ValueError(f"Expected model weights for {task}")
        entries[name] = result
    if len({row["sha256"] for row in entries.values()}) != len(entries):
        raise ValueError("Two snapshots have matching manifests")
    return dict(
        format=FORMAT,
        bundle_sha256=digest(bundle),
        base=data["base"],
        revision=data["revision"],
        snapshots=entries,
        files=sum(r["files"] for r in entries.values()),
        bytes=sum(r["bytes"] for r in entries.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=Path("artifacts/snapshots/v1"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    args = p.parse_args()
    output = args.reports / "snapshots.json"
    if output.resolve().is_relative_to(args.root.resolve()):
        p.error("Keep the verification index outside the snapshots")
    release = index(args.root, args.reports)
    atomic_json(output, release)
    for name, row in release["snapshots"].items():
        print(f"{name:22} {row['files']:5} files {row['bytes']:15,} bytes {row['sha256']}")
    print("Index", output, digest(output))
