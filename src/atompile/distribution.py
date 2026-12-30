"""List, restore and verify all thirteen versioned datasets and trained adapters."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from . import integrity, resources
from .version import __version__

INDEX = resources.SNAPSHOTS.with_name("hub-1.0.0.json")
PIN = "a1e1428ed8b70c285fb9b3a37374e606cd92e046fdb1788324ffee457888bb84"
ROOT = Path("artifacts/snapshots") / __version__


def inventory():
    """Use the same immutable registry from a checkout or an installed wheel."""
    raw = INDEX.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Modified 1.0.0 release registry")
    book = json.loads(raw)
    rows = book["snapshots"]
    if book["version"] != __version__ or len(rows) != 13:
        raise ValueError("Wrong release version or count")
    for k, v in rows.items():
        kind = "model" if k == "nanollm" or k.startswith("nanollm-") else "dataset"
        if (
            not re.fullmatch("[a-z]+(?:-[a-z]+)*", k)
            or v["repo_type"] != kind
            or v["repo_id"] != "nicktitterton/" + ("nanollm" if kind == "model" else "atompile")
            or not re.fullmatch("[a-f0-9]{40}", v["revision"])
            or not re.fullmatch("[a-f0-9]{64}", v["manifest"])
            or any(type(v[x]) is not int or v[x] <= 0 for x in ("files", "bytes"))
        ):
            raise ValueError("Unexpected release entry")
    return rows


def restore(name, destination, record, expected, *, workers):
    """Install a single pinned snapshot and leave an incomplete transfer resumable."""
    path = destination / name
    if path.is_symlink():
        raise ValueError("Choose a regular output folder")
    if path.exists():
        return integrity.verify(path, sha256=expected["sha256"])
    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError as exc:
        if exc.name != "huggingface_hub":
            raise
        raise RuntimeError(
            "Install the hub extra or 'huggingface-hub>=1,<3' to download missing files"
        ) from exc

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


def configure(sub):
    p = sub.add_parser("release", help=__doc__)
    p.add_argument("editions", nargs="*", metavar="EDITION", help="List all editions by default")
    acts = p.add_mutually_exclusive_group()
    acts.add_argument(
        "--get", action="store_true", help="Download and verify each selected edition"
    )
    acts.add_argument(
        "--verify", action="store_true", help="Hash a local copy without network access"
    )
    p.add_argument(
        "--out", type=Path, default=ROOT, help=f"Root of the named folders, default {ROOT}"
    )
    p.add_argument(
        "--limit-mb",
        type=int,
        default=1000,
        help="Combined size limit in decimal MB for --get (default 1000)",
    )
    p.add_argument("--workers", type=int, default=1, choices=range(1, 17))
    p.add_argument("--json", action="store_true", help="Print selected publication records as JSON")


def run(args):
    rows = inventory()
    if (args.get or args.verify) and not args.editions:
        raise ValueError("Name at least one edition. Run 'atompile release' to see the choices.")
    if set(args.editions) - set(rows):
        raise ValueError("Unknown edition. Choose a name from 'atompile release'.")
    chosen = {k: rows[k] for k in args.editions or sorted(rows)}
    total = sum(r["bytes"] for r in chosen.values())
    if args.get and total > args.limit_mb * 1_000_000:
        raise ValueError(
            f"Selection requires {total:,} bytes. Choose fewer editions or set --limit-mb."
        )
    for name, v in chosen.items():
        if args.verify or args.get:
            path = args.out / name
            if path.is_symlink():
                raise ValueError("Choose a regular output folder")
            if args.verify:
                result = integrity.verify(path, sha256=v["manifest"])
            else:
                result = restore(
                    name,
                    args.out,
                    {**v, "archive": v["revision"]},
                    dict(sha256=v["manifest"], files=v["files"], bytes=v["bytes"]),
                    workers=args.workers,
                )
            if result["files"] != v["files"] or result["bytes"] != v["bytes"]:
                raise ValueError("Unexpected file count or size")
            if not args.json:
                print(name, result["files"], "verified files at", path)
        elif not args.json:
            print(f"{name:20} {v['bytes']:15,} B  {v['tag']:20} {v['repo_id']}")
    if args.json:
        print(json.dumps(chosen, indent=2))
