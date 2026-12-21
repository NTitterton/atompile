"""Private validation pack of paired MP fields. Intentionally outside the release catalog."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .fetch import BLOCK, Budget, client, digest, fetch_all, gigabytes

HOST = "https://materialsproject-parsed.s3.amazonaws.com"
CREDIT = "Materials Project, Jain et al. (2013), https://doi.org/10.1063/1.4812323"
TERMS = "https://materialsproject.org/about/terms"
ROOT = Path(".local/research/materials-project")
PREFIXES = ("elfcars/mp-", "chgcars/mp-15", "chgcars/mp-19", "chgcars/mp-20", "chgcars/mp-23")
LIMIT = 60_000_000
TYPES = ("elfcars", "chgcars")


@dataclass(frozen=True)
class FieldFile:
    """The two files are always selected and interpreted as one measurement."""

    key: str
    size: int
    etag: str

    def __post_init__(self):
        if not re.fullmatch(r"(elfcars|chgcars)/mp-\d{1,12}\.json\.gz", self.key):
            raise ValueError("Unknown field key")
        if type(self.size) is not int or not 0 < self.size < 2**34:
            raise ValueError("Invalid field size")
        if not re.fullmatch(r"[a-f0-9]{32}(-[1-9]\d*)?", self.etag):
            raise ValueError("Invalid field object tag")
        if "-" in self.etag and (self.size - 1) // (8 * BLOCK) + 1 != int(self.etag[33:]):
            raise ValueError("Different upload part size. Review source.")

    @property
    def id(self):
        return self.key.split("/")[1].split(".")[0]

    @property
    def url(self):
        return HOST + "/" + self.key

    @property
    def checksum(self):
        return ("etag8:" if "-" in self.etag else "md5:") + self.etag

    @property
    def token(self):
        return hashlib.sha256(f"{self.url}:{self.size}:{self.checksum}".encode()).hexdigest()

    def local(self, root: Path):
        return root / self.id[-2:] / self.id / (self.key.split("/")[0] + ".json.gz")


def listing(network, prefix):
    """List a bounded public prefix, omitting headers and any identity data."""
    if prefix not in PREFIXES:
        raise ValueError("Unexpected bucket or type")
    options = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
    for _ in range(70):
        response = network.get(HOST + "/", params=options)
        response.raise_for_status()
        if len(response.content) > 2 * BLOCK:
            raise ValueError("Unexpected listing size")
        page = ET.fromstring(response.content)
        for item in page.findall("{*}Contents"):
            key = item.findtext("{*}Key")
            if key.startswith(prefix) and key.endswith(".json.gz"):
                yield key, int(item.findtext("{*}Size")), item.findtext("{*}ETag").strip('"')
        marker = page.findtext("{*}NextContinuationToken")
        if not marker:
            break
        options["continuation-token"] = marker
        time.sleep(0.2)


def select(cache):
    index = {k: {} for k in TYPES}
    with client() as network:
        for prefix in PREFIXES:
            path = cache / (prefix.replace("/", "-") + "index.json.gz")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                rows = list(listing(network, prefix))
                path.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
            group = index[prefix.split("/")[0]]
            for key, n, etag in json.loads(gzip.decompress(path.read_bytes())):
                if n == 0:
                    # The index contains some empty marker objects.
                    continue
                f = FieldFile(key, n, etag)
                if not key.startswith(prefix) or f.id in group:
                    raise ValueError("Unexpected listing content")
                group[f.id] = f
    ids = index["elfcars"].keys() & index["chgcars"].keys()
    ranked = sorted(ids, key=lambda v: hashlib.sha256(("mp-fields-v1/" + v).encode()).digest())
    for k in ranked:
        a, b = (index[g][k] for g in TYPES)
        if a.size + b.size <= LIMIT:
            yield (k, a.size, a.etag, b.size, b.etag)


def freeze(cache, lock):
    if lock.exists():
        raise ValueError("Retain the old lock and refresh in a separate directory")
    lock.parent.mkdir(parents=True, exist_ok=True)
    rows = list(select(cache))
    if not rows:
        raise ValueError("No pairs found")
    data = {
        "origin": HOST,
        "credit": CREDIT,
        "terms": TERMS,
        "use": "local research only",
        "selection": "public matched IDs, at most 60 MB per pair, SHA256(mp-fields-v1/ID)",
        "columns": ["task_id", "elf_size", "elf_tag", "chg_size", "chg_tag"],
        "pairs": rows,
    }
    blob = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
    lock.write_bytes(gzip.compress(blob, mtime=0))
    print(len(rows), "pairs,", sum(a + b for _, a, _, b, _ in rows), "bytes,", digest(lock))


def pairs(lock):
    data = json.loads(gzip.decompress(lock.read_bytes()))
    if data["origin"] != HOST or data["use"] != "local research only":
        raise ValueError("Wrong origin or collection")
    seen = set()
    for i, a, h1, b, h2 in data["pairs"]:
        elf = FieldFile(f"elfcars/{i}.json.gz", a, h1)
        chg = FieldFile(f"chgcars/{i}.json.gz", b, h2)
        if i in seen or a + b > LIMIT:
            raise ValueError("Duplicate or oversized pair")
        seen.add(i)
        yield elf, chg


def plan(lock, start, count):
    if start < 0 or count < 1:
        raise ValueError("Choose a nonempty interval")
    chosen = list(pairs(lock))[start : start + count]
    if not chosen:
        raise ValueError("Start is after the final record")
    return chosen


def collect(lock, raw, start, count, *, jobs, max_gb, reserve_gb):
    files = [field for pair in plan(lock, start, count) for field in pair]
    print("Pinned", len(files), "objects,", sum(f.size for f in files), "bytes", flush=True)
    fetch_all(files, raw, Budget(gigabytes(max_gb), gigabytes(reserve_gb)), jobs=jobs)
