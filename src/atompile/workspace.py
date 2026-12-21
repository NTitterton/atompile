"""Recover a compact simulator workspace directly from an AtomPile dataset snapshot."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from .fetch import atomic_json, digest

TASKS = ("gear", "bearing", "drive", "science")
AVAILABLE = (*TASKS, "assembly")
SPLITS = ("train", "validation", "test")


def mapping(tasks, splits, *, fields=False):
    """Generate fixed, local destinations without using arbitrary manifest paths."""
    from nanollm.gears.bank import GEARS
    from nanollm.gears.surface import CLOCKS

    if not tasks or not splits or set(tasks) - set(AVAILABLE) or set(splits) - set(SPLITS):
        raise ValueError("Select at least one supported task and split")
    if fields and not {"gear", "drive"}.intersection(tasks):
        raise ValueError("Fields require a gear task")
    base = "artifacts/atompile"
    result = {
        "provenance/catalog.json": "sources/catalog.json",
        "provenance/objects.csv": "sources/objects.csv",
        "provenance/Diamond_Machine_Parts.LICENSE": "third_party/Diamond_Machine_Parts.LICENSE",
    }
    if {"gear", "drive", "assembly"}.intersection(tasks):
        result["data/cad/reference/reference.parquet"] = f"{base}/reference.parquet"
    if "assembly" in tasks:
        folder = "provenance/assembly-inputs"
        result[f"{folder}/config.json"] = "configs/synthesis.json"
        if "test" in splits:
            result[f"{folder}/locked.json"] = "runs/original-evaluation/locked.json"
        for split in splits:
            run = "runs/original-evaluation" if split == "test" else "runs/synthesis"
            for role in ("supervision", "play") if split == "train" else [split]:
                for suffix in ("parquet", "json"):
                    name = f"{role}.{suffix}"
                    result[f"{folder}/{name}"] = f"{run}/questions/{name}"
    if "science" in tasks:
        for cfg, group in (("trial", "science"), ("continuation", "extra")):
            result[f"provenance/{cfg}-science.json"] = f".local/trial/{group}/manifest.json"
            for split in splits:
                if split == "test" and cfg == "trial":
                    continue
                result[f"data/{cfg}_science/{split}/{split}.parquet"] = (
                    f".local/trial/{group}/{split}.parquet"
                )
    for split in splits:
        if "bearing" in tasks:
            result[f"data/bearings/{split}/{split}.parquet"] = f"{base}/bearings/{split}.parquet"
        for flag, key in (
            ("gear" in tasks, "loads"),
            ("drive" in tasks, "moving"),
            (fields, "fields"),
        ):
            if flag:
                for pair in GEARS[split]:
                    for k in CLOCKS:
                        name = f"{pair}-k{k}.parquet"
                        result[f"data/gear_{key}/{split}/{name}"] = (
                            f"{base}/gears/{key}/{split}/{name}"
                        )
        for task in sorted(set(tasks) - {"science", "assembly"}):
            for role in ("train", "play") if split == "train" else [split]:
                dest = f".local/trial/{task}/{role}"
                result[f"data/design/{role}/{task}.parquet"] = dest + ".parquet"
                result[f"provenance/briefs/{task}-{role}.json"] = dest + ".json"
    return result


def restore(snapshot: Path, dest: Path, tasks=TASKS, splits=SPLITS, *, fields=False, sha256=None):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Choose a new study directory: {dest}")
    plan = mapping(tasks, splits, fields=fields)
    manifest = snapshot / "manifest.json"
    signature = digest(manifest)
    if sha256 and signature != sha256:
        raise ValueError("Unexpected snapshot manifest")
    info = json.loads(manifest.read_bytes())["files"]
    if set(plan) - info.keys():
        raise ValueError(f"Snapshot lacks {min(set(plan) - info.keys())}")
    size = sum(info[path]["bytes"] for path in plan)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(dest.parent).free < size + 1_000_000_000:
        raise ValueError("Insufficient disk for a verified study copy")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".atompile-") as folder:
        root = Path(folder) / "study"
        for key, local in plan.items():
            source = snapshot / key
            target = root / local
            target.parent.mkdir(parents=True, exist_ok=True)
            if not source.is_file() or source.stat().st_size != info[key]["bytes"]:
                raise ValueError(f"Missing or short table {key}")
            shutil.copyfile(source, target)
            if digest(target) != info[key]["sha256"]:
                raise ValueError(f"Changed table {key}")
        for key, local in plan.items():
            if (
                key.startswith("provenance/assembly-inputs/")
                and "/questions/" in local
                and local.endswith(".json")
            ):
                from nanollm.gears.tournament import fingerprint

                doc = json.loads((root / local).read_bytes())
                cfg = json.loads((root / "configs/synthesis.json").read_bytes())
                role = Path(local).stem
                lock = root / "runs/original-evaluation/locked.json"
                if (
                    doc["settings"] != fingerprint(cfg)
                    or doc["sha256"] != digest((root / local).with_suffix(".parquet"))
                    or doc["role"] != role
                    or doc["lock"] != (digest(lock) if role == "test" else None)
                    or doc["receipt"]["reference"]
                    != digest(root / "artifacts/atompile/reference.parquet")
                ):
                    raise ValueError("Unmatched archived assembly context")
            if not key.startswith("provenance/briefs/"):
                continue
            metadata = json.loads((root / local).read_bytes())
            if digest((root / local).with_suffix(".parquet")) != metadata["sha256"]:
                raise ValueError(f"Mismatched task data {local}")
            for name, expected in metadata.get("input_hashes", {}).items():
                motion = f"data/gear_moving/{metadata['split']}/{name}"
                if motion not in plan or info[motion]["sha256"] != expected:
                    raise ValueError("Missing or different machine simulations")
        result = dict(
            manifest_sha256=signature,
            bytes=size,
            files=len(plan),
            tasks=list(tasks),
            splits=list(splits),
        )
        atomic_json(root / "study.json", dict(**result, mapping=plan))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        root.rename(dest)
    return result
