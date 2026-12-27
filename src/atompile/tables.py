"""Fetch selected public AtomPile shards for the snapshot reader or a rotor experiment."""

from __future__ import annotations

import json
import os
import shutil
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from atompile.fetch import digest
from atompile.snapshot import Snapshot

DEFAULT = Path("artifacts/tables")
CREDITS = (
    "provenance/catalog.json",
    "provenance/objects.csv",
    "provenance/Diamond_Machine_Parts.LICENSE",
)
ROTORS = (
    ("assembly_parts", "reference"),
    ("large_parts", "reference"),
    ("reducer_parts", "reference"),
    ("reducer_motion", "test"),
)
PROOF = tuple("provenance/reducer/" + k + ".json" for k in ("protocol", "report", "sealed"))
PUBLIC = "HUB-MANIFEST.json"


def path_for(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or name != path.as_posix() or not path.name:
        raise ValueError("Unexpected file name")
    target = root / path
    if target.resolve() != target or target.is_symlink():
        raise ValueError("Unexpected link inside the partial snapshot")
    return target


def check(path, sha, size):
    if (
        path.is_symlink()
        or not path.is_file()
        or (size is not None and path.stat().st_size != size)
        or digest(path) != sha
    ):
        raise ValueError(f"Wrong file at {path}")


def fetch(ref, revision, key, scratch):
    try:
        from huggingface_hub import hf_hub_download
    except ModuleNotFoundError as exc:
        if exc.name != "huggingface_hub":
            raise
        raise RuntimeError(
            "Install the hub extra or 'huggingface-hub>=1,<3' to download missing files"
        ) from exc

    return Path(
        hf_hub_download(
            repo_id=ref["repo_id"],
            repo_type="dataset",
            revision=revision,
            filename=key,
            local_dir=scratch,
            token=False,
        )
    )


def get(root, ref, key, sha, *, verify, name=None, size=None, archive=False):
    path = path_for(root, name or key)
    if not path.exists() and not verify:
        version = ref["archive" if archive else "revision"]
        with TemporaryDirectory(dir=root) as scratch:
            source = fetch(ref, version, key, scratch)
            check(source, sha, size)
            path.parent.mkdir(parents=True, exist_ok=True)
            # Publish without replacing an existing file, even across concurrent invocations.
            with suppress(FileExistsError):
                os.link(source, path)
    check(path, sha, size)
    return path


def check_selection(tables, offset, take, rotors):
    if not (tables or rotors):
        raise ValueError("Choose --rotors or --table CONFIG SPLIT")
    if (offset or take is not None) and (rotors or len(tables) != 1):
        raise ValueError("A row range needs exactly one table")


def choose(snapshot, tables, offset, take, rotors):
    tables = list(tables)
    check_selection(tables, offset, take, rotors)
    selected = {key for key in CREDITS if key in snapshot.files}
    # A discrete repair is ambiguous without the numbered cuts and mount increments.
    # Include definitions when present. Leave results and deployment choices out.
    if "provenance/rivals.json" in snapshot.files:
        selected.add("provenance/rivals.json")
        if "provenance/layout.json" in snapshot.files:
            selected.add("provenance/layout.json")
    if rotors:
        tables.extend(ROTORS)
        selected.update(PROOF)
    selections = []
    for name, split in dict.fromkeys(map(tuple, tables)):
        files = list(snapshot.shards(name, split, offset=offset, take=take))
        selected.update(key for key, _, _ in files)
        selections.append(
            dict(
                config=name,
                split=split,
                offset=offset,
                selected_rows=sum(n for _, _, n in files),
                stored_rows=sum(snapshot.files[k]["rows"] for k, _, _ in files),
            )
        )
    return sorted(selected), selections


def obtain(
    name="atompile",
    *,
    tables=(),
    rotors=False,
    offset=0,
    take=None,
    out=DEFAULT,
    verify=False,
    plan=False,
    limit_mb=100,
):
    """Download or verify pinned public shards. The wheel holds both manifest digests.

    `out` is the parent of the edition folder. A plan can fetch two manifests.
    Verification uses only local files. Use `atompile.snapshot.Snapshot` on the
    resulting directory to read the selected rows.
    """
    from . import guide

    editions = guide.read()["editions"]
    if name not in editions:
        raise ValueError(f"Unknown dataset {name!r}. Use 'atompile find' for published tables")
    row = editions[name]
    # Catch invalid selections before touching the network or creating a destination.
    tables = list(tables)
    available = {(t["config"], t["split"]): t["parts"] for t in row["tables"]}
    for config, split in tables:
        if (config, split) not in available:
            raise ValueError(f"No table {config}/{split} in {name}")
        guide.sizes(available[config, split], offset, take)
    ref = dict(
        repo_id="nicktitterton/atompile",
        revision=row["revision"],
        archive=row["archive"],
        manifest=row["public_manifest"],
    )
    return restore(
        name,
        ref,
        row["manifest"],
        tables=tables,
        rotors=rotors,
        offset=offset,
        take=take,
        out=out,
        verify=verify,
        plan=plan,
        limit_mb=limit_mb,
    )


def restore(
    name,
    ref,
    sha,
    *,
    tables=(),
    rotors=False,
    out=DEFAULT,
    offset=0,
    take=None,
    verify=False,
    plan=False,
    limit_mb=100,
):
    """Check both manifest revisions. Data must have the archive identity used for training."""
    tables = list(tables)
    check_selection(tables, offset, take, rotors)
    if not isinstance(name, str) or not name.isascii() or not name.replace("-", "").isalnum():
        raise ValueError("Invalid edition name")
    if (
        (rotors and name != "atompile")
        or (plan and verify)
        or type(limit_mb) is not int
        or limit_mb < 1
    ):
        raise ValueError("Invalid selection or size limit")
    folder = Path(out) / name
    if folder.is_symlink():
        raise ValueError("Choose a regular folder")
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    root = folder.resolve(strict=True)
    if not root.is_dir() or (any(root.iterdir()) and not (root / PUBLIC).is_file()):
        raise ValueError("Use a separate destination for partial downloads")
    # The current notice describes the public data. Keep its manifest separate from v1.
    current = get(root, ref, "manifest.json", ref["manifest"], name=PUBLIC, verify=verify)
    archived = get(root, ref, "manifest.json", sha, verify=verify, archive=True)
    new = json.loads(current.read_bytes())
    snapshot = Snapshot(root, sha256=sha)
    selected, queries = choose(snapshot, tables, offset, take, rotors)
    files = new["files"]
    if any(files[k] != snapshot.files[k] for k in selected):
        raise ValueError("Branch differs from the archived data")
    selected.append("LICENSE.md")
    size = (
        sum(files[k]["bytes"] for k in selected) + current.stat().st_size + archived.stat().st_size
    )
    missing = [k for k in selected if not path_for(root, k).exists()]
    todo = sum(files[k]["bytes"] for k in missing)
    report = dict(
        edition=name,
        archive=ref["archive"],
        public=ref["revision"],
        manifest=sha,
        tables=queries,
        files=len(selected) + 2,
        bytes=size,
        paths=[PUBLIC, "manifest.json", *selected],
    )
    if plan:
        return dict(report, missing_bytes=todo)
    if not verify:
        if todo > limit_mb * 1_000_000:
            raise ValueError(
                f"Missing files need {todo} bytes. Increase --limit-mb or reduce the requested rows"
            )
        if todo > shutil.disk_usage(root).free:
            raise OSError("Insufficient disk space")
    for key in selected:
        record = files[key]
        path = get(root, ref, key, record["sha256"], size=record["bytes"], verify=verify)
        if "rows" in record:
            with pq.ParquetFile(path) as tab:
                if tab.metadata.num_rows != record["rows"]:
                    raise ValueError(f"Wrong row count at {key}")
    return report


def configure(p, *, choices=None):
    p.add_argument(
        "edition",
        nargs="?",
        choices=choices,
        default="atompile",
        help="Published dataset name from atompile find (default atompile)",
    )
    p.add_argument(
        "--table",
        nargs=2,
        action="append",
        metavar=("CONFIG", "SPLIT"),
        default=[],
        help="Fetch these table shards. Repeat for more than one split.",
    )
    p.add_argument(
        "--rotors", action="store_true", help="All rotor parts and the reference reducer experiment"
    )
    p.add_argument("--offset", type=int, default=0, help="First requested row, counting from zero")
    p.add_argument("--take", type=int, help="Rows requested. Transfers include whole shards")
    p.add_argument(
        "--limit-mb", type=int, default=100, help="Maximum additional MB after the two manifests"
    )
    p.add_argument("--out", type=Path, default=DEFAULT, help="Parent directory for partial copies")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan",
        action="store_true",
        help="Download only missing manifests, then print the selection size",
    )
    mode.add_argument("--verify", action="store_true", help="Recheck the selection offline")


def run(args, fetch_tables=obtain):
    report = fetch_tables(
        args.edition,
        tables=args.table,
        rotors=args.rotors,
        out=args.out,
        offset=args.offset,
        take=args.take,
        verify=args.verify,
        plan=args.plan,
        limit_mb=args.limit_mb,
    )
    print(json.dumps(report, indent=2))
