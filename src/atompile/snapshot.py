"""List local AtomPile tables and read a range without requiring the other shards."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from .atlas import referenced

TABLE = re.compile(r"data/([\w-]+)/([\w-]+)/[\w.-]+\.parquet", re.ASCII)


class Snapshot:
    """An index backed by manifest.json. Physical shards are checked when opened."""

    def __init__(self, root, *, sha256=None):
        self.root = Path(root).resolve(strict=True)
        path = self.root / "manifest.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular manifest.json")
        raw = path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if sha256 is not None and sha256 != self.sha256:
            raise ValueError("Different snapshot manifest SHA-256")
        manifest = json.loads(raw)
        if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
            raise ValueError("Missing dataset manifest")
        self.files = manifest["files"]
        self._parts = defaultdict(list)
        counts = defaultdict(dict)
        for key, row in sorted(self.files.items()):
            if not isinstance(row, dict):
                raise ValueError("Invalid file metadata")
            if not key.startswith("data/") and "config" not in row:
                continue
            match = TABLE.fullmatch(key)
            if (
                not match
                or match.groups() != (row.get("config"), row.get("split"))
                or any(type(row.get(k)) is not int or row[k] <= 0 for k in ("rows", "bytes"))
                or not re.fullmatch("[a-f0-9]{64}", str(row.get("sha256")))
            ):
                raise ValueError(f"Invalid table entry {key}")
            config, split = match.groups()
            self._parts[config, split].append(key)
            counts[config][split] = counts[config].get(split, 0) + row["rows"]
        if not counts or counts != manifest.get("counts"):
            raise ValueError("Expected an AtomPile dataset with matching split counts")
        self.counts = dict(counts)

    def tables(self, config=None, split=None):
        """Get size and coverage using just the manifest, even before copying any tables."""
        rows = []
        for (name, part), keys in self._parts.items():
            if (config is None or name == config) and (split is None or part == split):
                rows.append(
                    dict(
                        config=name,
                        split=part,
                        rows=self.counts[name][part],
                        shards=len(keys),
                        bytes=sum(self.files[k]["bytes"] for k in keys),
                    )
                )
        if not rows:
            raise ValueError(f"No matching table for {config} {split or ''}")
        return rows

    def shards(self, config, split, *, offset=0, take=None):
        """Return (path, local offset, count) for each intersection in filename order."""
        if (
            type(offset) is not int
            or offset < 0
            or (take is not None and (type(take) is not int or take < 1))
        ):
            raise ValueError("Use a nonnegative offset and a positive row limit")
        if (config, split) not in self._parts:
            raise ValueError(f"Choose one configuration and split, got {config} {split}")
        total = self.counts[config][split]
        if offset >= total:
            raise ValueError(f"Offset must be below {total} rows")
        remaining = total - offset if take is None else min(take, total - offset)
        for key in self._parts[config, split]:
            size = self.files[key]["rows"]
            if offset >= size:
                offset -= size
                continue
            count = min(remaining, size - offset)
            yield key, offset, count
            remaining -= count
            if not remaining:
                break
            offset = 0

    def _open(self, key):
        path = self.root / key
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Expected a regular file at {key}")
        reader = pq.ParquetFile(referenced(self.root, self.files, key))
        if reader.metadata.num_rows != self.files[key]["rows"]:
            reader.close()
            raise ValueError(f"Different row count for {key}")
        return reader

    def schema(self, config, split):
        """Read the first shard only."""
        key, _, _ = next(self.shards(config, split))
        with self._open(key) as reader:
            return reader.schema_arrow

    def batches(self, config, split, *, columns=None, offset=0, take=None, batch_size=128):
        """Stream Arrow batches in one split, as stored, with optional column projection."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Use a positive batch size")
        schema = None
        for key, skip, count in self.shards(config, split, offset=offset, take=take):
            with self._open(key) as reader:
                if schema is None:
                    schema = reader.schema_arrow
                    if columns is not None and (
                        not isinstance(columns, (list, tuple))
                        or not columns
                        or len(set(columns)) != len(columns)
                        or set(columns) - set(schema.names)
                    ):
                        raise ValueError(f"Choose distinct columns from {schema.names}")
                elif not schema.equals(reader.schema_arrow):
                    raise ValueError(f"Different schema for {key}")
                groups = []
                available = 0
                for i in range(reader.num_row_groups):
                    size = reader.metadata.row_group(i).num_rows
                    if not groups and skip >= size:
                        skip -= size
                        continue
                    groups.append(i)
                    available += size
                    if available >= skip + count:
                        break
                for batch in reader.iter_batches(
                    batch_size=min(batch_size, skip + count),
                    row_groups=groups,
                    columns=columns,
                    use_threads=False,
                ):
                    if skip >= len(batch):
                        skip -= len(batch)
                        continue
                    part = batch.slice(skip, count)
                    yield part
                    count -= len(part)
                    if not count:
                        break
                    skip = 0
                if count:
                    raise ValueError(f"Missing rows in {key}")
