"""Download exact, checked AtomPile v1 files from public Hugging Face revisions."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile import integrity
from atompile.fetch import digest

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "reports/snapshots.json"
HUB = ROOT / "reports/hub-v1.json"
DEFAULT = Path("artifacts/snapshots/v1")


def inventory():
    return checked_registry(HUB, INDEX)


def checked_registry(hub, index, *, experiments=False):
    """Validate all public revision pointers before a download."""
    catalog = json.loads(hub.read_bytes())
    original = json.loads(index.read_bytes())["snapshots"]
    available = catalog["snapshots"]
    if catalog["index"] != digest(index) or available.keys() != original.keys():
        raise ValueError("The Hub record and the snapshot inventory disagree")
    for name, r in available.items():
        adapter = original[name]["kind"] == "adapter"
        repo = "nicktitterton/nanollm" if adapter else "nicktitterton/atompile"
        branch = "main" if name in ("nanollm", "atompile") else name.removeprefix("nanollm-")
        if (
            not re.fullmatch("[a-z0-9]+(?:-[a-z0-9]+)*", name)
            or r["repo_id"] != repo
            or r["repo_type"] != ("model" if adapter else "dataset")
            or r["branch"] != (name if experiments else branch)
            or not all(re.fullmatch("[a-f0-9]{40}", r[k]) for k in ("archive", "revision"))
            or not re.fullmatch("[a-f0-9]{64}", r["manifest"])
            or r["archive"] == r["revision"]
            or r["manifest"] == original[name]["sha256"]
            or r["bytes"] <= original[name]["bytes"]
            or r["files"] != original[name]["files"] + 1
        ):
            raise ValueError("Inconsistent Hub release at " + name)
    return available, original


def obtain(name, destination, *, workers=4):
    available, original = inventory()
    return restore(name, destination, available[name], original[name], workers=workers)


def restore(name, destination, record, expected, *, workers):
    """Install a single pinned snapshot and leave an incomplete transfer resumable."""
    path = destination / name
    if path.is_symlink():
        raise ValueError("Choose a regular output folder")
    if path.exists():
        return integrity.verify(path, sha256=expected["sha256"])
    from huggingface_hub import snapshot_download

    destination.mkdir(exist_ok=True, parents=True)
    prefix = destination.parent / (".atom-download-" + name + "-" + record["archive"])
    if prefix.is_symlink():
        raise ValueError("Unexpected symbolic link")
    if shutil.disk_usage(destination).free < expected["bytes"] and not prefix.exists():
        raise OSError("Insufficient free space for " + name)
    prefix.mkdir(exist_ok=True)
    scratch = prefix / "files"
    if scratch.is_symlink():
        raise ValueError("Unexpected symbolic link")
    snapshot_download(
        record["repo_id"],
        repo_type=record["repo_type"],
        revision=record["archive"],
        local_dir=scratch,
        token=False,
        max_workers=workers,
        ignore_patterns=[".gitattributes"],
    )
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    with TemporaryDirectory(dir=prefix) as folder:
        # Keep the Hub's transfer cache out of the exact scientific snapshot.
        extra = scratch / ".cache"
        cache = Path(folder) / "cache"
        if extra.exists():
            extra.rename(cache)
        try:
            verified = integrity.verify(scratch, sha256=expected["sha256"])
            if verified["files"] != expected["files"] or verified["bytes"] != expected["bytes"]:
                raise ValueError("Wrong release size")
            scratch.rename(path)
        except BaseException:
            if cache.exists() and scratch.exists() and not extra.exists():
                cache.rename(extra)
            raise
    if not any(prefix.iterdir()):
        prefix.rmdir()
    return verified


def main():
    options, original = inventory()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", metavar="EDITION")
    parser.add_argument("--all", action="store_true", help="Fetch the 47.45 GB v1 release")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args()
    if args.all and args.names:
        parser.error("Choose individual editions or --all")
    names = list(original) if args.all else list(dict.fromkeys(args.names))
    if not names:
        for name, item in original.items():
            print(
                name,
                item["bytes"],
                "bytes",
                options[name]["archive"],
            )
        return
    for k in names:
        if k not in options:
            parser.error(f"Unknown edition {k}. Run with no arguments to list available revisions.")
    for k in names:
        print(k, original[k]["bytes"], "bytes", flush=True)
        print(k, obtain(k, args.out, workers=args.workers), flush=True)
    if args.all:
        print(integrity.verify_all(args.out, index=INDEX))


if __name__ == "__main__":
    main()
