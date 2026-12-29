"""Build the offline table directory from public manifests and verified Parquet shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import download_tables as tables
import download_v1
import pyarrow.parquet as pq

from atompile import guide, storage
from atompile.atlas import referenced
from atompile.fetch import digest
from atompile.snapshot import Snapshot


def fields(db, name, split):
    """Check every physical schema in the split, including late shards."""
    schema = None
    chunks = []
    for key, _, count in db.shards(name, split):
        path = referenced(db.root, db.files, key)
        with pq.ParquetFile(path) as part:
            value = [[f.name, str(f.type)] for f in part.schema_arrow]
            if len({v[0] for v in value}) != len(value) or part.metadata.num_rows != count:
                raise ValueError("Inconsistent fields or rows in " + key)
            if schema is not None and schema != value:
                raise ValueError("Column names or types change at " + key)
            schema = value
        chunks.append([count, db.files[key]["bytes"]])
    if not schema:
        raise ValueError("Expected nonempty schema")
    return schema, chunks


def edition(folder, public, key, ref, sha, schemas):
    db = Snapshot(folder / key, sha256=sha)
    meta = public / key / tables.PUBLIC
    manifest = db.root / "manifest.json"
    if meta.is_symlink() or digest(meta) != ref["manifest"]:
        raise ValueError("Unverified public file list for " + key)
    files = json.loads(meta.read_bytes())["files"]
    if "LICENSE.md" in db.files:
        raise ValueError("Unexpected public license in raw snapshot")
    entries = []
    required = set()
    for t in db.tables():
        name, split = t["config"], t["split"]
        keys, rows = tables.choose(db, [(name, split)], 0, None, False)
        if rows[0]["stored_rows"] != t["rows"] or any(db.files[p] != files[p] for p in keys):
            raise ValueError("Mismatch between archive and published table")
        required.add(tuple(p for p in keys if "rows" not in files[p]))
        columns, parts = fields(db, name, split)
        if columns not in schemas:
            schemas.append(columns)
        entries.append(dict(config=name, split=split, schema=schemas.index(columns), parts=parts))
    if len(required) != 1:
        raise ValueError("Expected the same supporting documents across this edition")
    shared = sorted([*required.pop(), "LICENSE.md"])
    return dict(
        revision=ref["revision"],
        archive=ref["archive"],
        branch=ref["branch"],
        manifest=sha,
        public_manifest=ref["manifest"],
        manifest_bytes=meta.stat().st_size + manifest.stat().st_size,
        other_bytes=sum(files[p]["bytes"] for p in shared),
        other_files=len(shared),
        tables=entries,
    )


def build(first, later, public, *, fetch=False):
    original = download_v1.inventory()[0]
    book = dict(format=guide.FORMAT, editions={}, schemas=[])
    for key, (ref, sha) in sorted(tables.releases().items()):
        source = first if key in original else later
        if fetch:
            row = Snapshot(source / key, sha256=sha).tables()[0]
            tables.obtain(
                key, tables=[(row["config"], row["split"])], out=public, take=1, plan=True
            )
        data = edition(source, public, key, ref, sha, book["schemas"])
        book["editions"][key] = data
        print(key, len(data["tables"]), flush=True)
    return guide.validate(book)


def render(book):
    # One schema or split per line keeps regenerated files reviewable.
    def compact(v):
        return json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    blocks = []
    for k, data in book["editions"].items():
        desc = compact({key: v for key, v in data.items() if key != "tables"})
        stems = ",\n".join("      " + compact(r) for r in data["tables"])
        blocks.append(
            "    " + compact(k) + ": " + desc[:-1] + ', "tables":[\n' + stems + "\n    ]}"
        )
    schemas = ",\n".join("    " + compact(row) for row in book["schemas"])
    return (
        '{\n  "format": '
        + compact(book["format"])
        + ',\n  "editions": {\n'
        + ",\n".join(blocks)
        + '\n  },\n  "schemas": [\n'
        + schemas
        + "\n  ]\n}\n"
    )


def page(book):
    """Embed data only. Use text nodes in the template for all rendered values."""
    template = Path(__file__).with_suffix(".html").read_text()
    if template.count("{{DIRECTORY}}") != 1:
        raise ValueError("Expected a single data slot")
    data = render(book).replace("<", r"\u003c")
    return template.replace("{{DIRECTORY}}", data)


def export(path, text, verify):
    if verify or path.exists():
        if path.read_text() != text:
            raise ValueError("Table guide differs. Choose a new destination to review.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as f:
            f.write(text)
    print(path, digest(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v1", type=Path, default=Path("artifacts/snapshots/v1"))
    p.add_argument("--experiments", type=Path, default=Path("artifacts/experiments"))
    p.add_argument(
        "--also",
        action="append",
        type=Path,
        default=[],
        metavar="ROOT",
        help="Additional roots with other complete experiment snapshots",
    )
    p.add_argument("--manifests", type=Path, default=tables.DEFAULT)
    p.add_argument("--out", type=Path, default=guide.INDEX)
    p.add_argument("--page", type=Path, help="Also write the offline browser to this new path")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--fetch-manifests",
        action="store_true",
        help="Retrieve missing file lists with --plan. No dataset shards will be downloaded",
    )
    mode.add_argument(
        "--from-index",
        action="store_true",
        help="Use the saved index without re-reading the datasets",
    )
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.from_index and not args.page:
        p.error("--from-index requires --page")
    book = (
        guide.read(args.out)
        if args.from_index
        else build(
            args.v1,
            storage.folders(args.experiments, args.also),
            args.manifests,
            fetch=args.fetch_manifests,
        )
    )
    text = render(book)
    if json.loads(text) != book:
        raise ValueError("Lossy guide encoding")
    export(args.out, text, args.verify)
    if args.page:
        export(args.page, page(book), args.verify)


if __name__ == "__main__":
    main()
