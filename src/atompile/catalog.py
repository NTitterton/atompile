"""An immutable object index. Catalog bytes are distinct from bytes collected."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

from .resources import SOURCES

ALLOWED_LICENSES = {"cc-by-4.0", "cc0-1.0", "mit"}
ALLOWED_HOSTS = {
    "huggingface.co",
    "dl.fbaipublicfiles.com",
    "data.caltech.edu",
    "zenodo.org",
    "codeload.github.com",
}


@dataclass(frozen=True)
class Source:
    id: str
    family: str
    reader: str
    license: str
    origin: str
    version: str
    credit: str
    role: str = "pool"

    def __post_init__(self):
        if not (
            self.license in ALLOWED_LICENSES
            or (
                self.family == "weights" and self.reader == "model" and self.license == "apache-2.0"
            )
        ) or self.role not in {"pool", "audit", "reference"}:
            raise ValueError(f"Check terms and partition for {self.id}")
        if not re.fullmatch(r"[a-z0-9-]+", self.id) or not self.version or not self.credit:
            raise ValueError(f"Incomplete source {self.id}")


@dataclass(frozen=True)
class Shard:
    source: Source
    path: str
    size: int
    checksum: str
    url: str

    def __post_init__(self):
        parsed = urlsplit(self.url)
        if parsed.scheme != "https" or parsed.netloc not in ALLOWED_HOSTS:
            raise ValueError(f"Unexpected origin for {self.path}")
        if (
            self.size <= 0
            or ".." in PurePosixPath(self.path).parts
            or not re.fullmatch(r"[a-zA-Z0-9][A-Za-z0-9./_-]+", self.path)
        ):
            raise ValueError(f"Invalid object {self.path}")
        if not re.fullmatch(
            r"(sha256:[a-f0-9]{64}|md5:[a-f0-9]{32}|etag:[a-f0-9]{32}-\d+)", self.checksum
        ):
            raise ValueError(f"Missing or invalid integrity check for {self.path}")

    @property
    def key(self):
        return self.source.id + "/" + self.path

    @property
    def token(self):
        # Keep the same key across runs, invalidate it on any change to the source.
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def local(self, root: Path):
        return root / self.source.id / self.token[:16] / self.path

    def row(self):
        return (self.source.id, self.path, self.size, self.checksum, self.url)


def hub_object(source: Source, path: str, size: int, sha256: str):
    url = f"{source.origin}/resolve/{source.version}/{quote(path)}"
    return Shard(source, path, size, "sha256:" + sha256, url)


class Catalog:
    def __init__(self, shards: list[Shard]):
        self.shards = sorted(shards, key=lambda s: s.key)
        self.by_key = {s.key: s for s in shards}
        self.sources = {s.source.id: s.source for s in shards}
        if len(self.by_key) != len(shards) or not shards:
            raise ValueError("Expected unique object keys and a nonempty manifest")
        if any(self.sources[s.source.id] != s.source for s in shards):
            raise ValueError("Conflicting source metadata")
        # One version of each physical object. Similar configurations still need grouping downstream.
        checks = [s.checksum for s in shards]
        if len(set(checks)) != len(checks):
            duplicate = dict(Counter(checks).most_common(1))
            raise ValueError(f"Identical payload listed twice: {duplicate}")

    @classmethod
    def load(cls, directory: Path = SOURCES):
        sources = {
            v["id"]: Source(**v) for v in json.loads((directory / "catalog.json").read_text())
        }
        with (directory / "objects.csv").open(newline="") as f:
            catalog = cls(
                [
                    Shard(sources[v["source"]], v["path"], int(v["bytes"]), v["checksum"], v["url"])
                    for v in csv.DictReader(f)
                ]
            )
        if catalog.sources != sources:
            raise ValueError("Unused source in catalog")
        return catalog

    def write(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        sources = [asdict(self.sources[x]) for x in sorted(self.sources)]
        (directory / "catalog.json").write_text(
            json.dumps(sources, ensure_ascii=False, indent=2) + "\n"
        )
        with (directory / "objects.csv").open("w", newline="") as f:
            rows = csv.writer(f, lineterminator="\n")
            rows.writerow(("source", "path", "bytes", "checksum", "url"))
            rows.writerows(o.row() for o in self.shards)

    def select(self, names=(), *, first=None, reader=None):
        known = set(self.sources) | {v.family for v in self.sources.values()}
        if extra := set(names) - known:
            raise ValueError(f"Unknown source or family {sorted(extra)}")
        if first is not None and first < 1:
            raise ValueError("The object limit per source must be positive")
        counts = Counter()
        for s in self.shards:
            if names and not set(names).intersection((s.source.id, s.source.family)):
                continue
            if reader and s.source.reader != reader:
                continue
            counts[s.source.id] += 1
            if first is None or counts[s.source.id] <= first:
                yield s
