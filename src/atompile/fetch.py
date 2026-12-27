"""Anonymous, resumable acquisition with explicit transfer and scratch budgets."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from .catalog import Shard

BLOCK = 2**20
GB = 10**9


def digest(path: Path, name="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, name).hexdigest()


def multipart_tag(path: Path, width=5 * BLOCK):
    """Verify a multipart object using the part size of the specific release."""
    if width not in {5 * BLOCK, 8 * BLOCK}:
        raise ValueError("Unknown multipart part size")
    outer = hashlib.md5(usedforsecurity=False)
    count = 0
    with path.open("rb") as data:
        while block := data.read(width):
            outer.update(hashlib.md5(block, usedforsecurity=False).digest())
            count += 1
    return f"{outer.hexdigest()}-{count}"


PARTS = {"etag": 5 * BLOCK, "etag8": 8 * BLOCK}


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def gigabytes(gb):
    gb = float(gb)
    if not math.isfinite(gb) or gb <= 0:
        raise ValueError("Use a positive finite budget in decimal GB")
    return int(gb * GB)


@dataclass
class Budget:
    limit: int
    reserve: int
    written: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def charge(self, size):
        with self._lock:
            if self.written + size > self.limit:
                raise ValueError("Transfer limit exhausted")
            self.written += size

    @property
    def transferred(self):
        with self._lock:
            return self.written

    def check(self, directory: Path, remaining: int):
        if remaining < 0:
            raise ValueError("Partial object longer than the pinned size")
        required = self.transferred + remaining
        if required > self.limit:
            raise ValueError(f"Transfer limit exceeded. Need {required:,} bytes")
        if shutil.disk_usage(directory).free < remaining + self.reserve:
            raise ValueError("Insufficient disk space above the configured reserve")


@dataclass(frozen=True)
class Receipt:
    key: str
    token: str
    size: int
    sha256: str
    upstream: str
    complete: bool


def client():
    return httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(75, connect=30),
        headers={
            "Accept-Encoding": "identity",
            "User-Agent": "AtomPile/0.2 (+research; public data)",
        },
    )


def receipt_path(path: Path):
    return path.with_name(path.name + ".receipt.json")


def on_disk(shard: Shard, root: Path, length: int | None = None):
    raw = shard.local(root)
    if length is None or length == shard.size:
        return raw
    if not 0 < length < shard.size:
        raise ValueError("Invalid prefix size")
    return raw.with_name(raw.name + f".first-{length}")


def verify(shard: Shard, path: Path, *, length=None, etag=None):
    length = shard.size if length is None else length
    if path.stat().st_size != length:
        raise ValueError(f"Wrong length for {shard.key}")
    sha = digest(path)
    algo, expected = shard.checksum.split(":")
    if length == shard.size and algo in ("sha256", "md5"):
        if (sha if algo == "sha256" else digest(path, algo)) != expected:
            raise ValueError(f"Digest mismatch for {shard.key}")
    elif algo in PARTS:
        if length == shard.size:
            if multipart_tag(path, PARTS[algo]) != expected:
                raise ValueError(f"Multipart checksum mismatch for {shard.key}")
        elif etag != expected:
            raise ValueError(f"Changed source for {shard.key}")
    elif algo not in {"sha256", "md5"}:
        raise ValueError("Unsupported upstream checksum")
    return Receipt(shard.key, shard.token, length, sha, shard.checksum, length == shard.size)


def check_receipt(shard, path, length=None, *, rehash=False):
    proof = receipt_path(path)
    r = Receipt(**json.loads(proof.read_bytes()))
    length = shard.size if length is None else length
    algo, expected = shard.checksum.split(":")
    if (
        r.key != shard.key
        or r.token != shard.token
        or r.size != length
        or path.stat().st_size != length
        or r.complete != (length == shard.size)
        or r.upstream != shard.checksum
        or (rehash and r.sha256 != digest(path))
        or (
            rehash and r.complete and algo in PARTS and multipart_tag(path, PARTS[algo]) != expected
        )
    ):
        raise ValueError(f"Corrupt cache entry for {shard.key}")
    return r


def _stream(network, shard, part, length, budget):
    pos = part.stat().st_size if part.exists() else 0
    budget.check(part.parent, length - pos)
    ranged = pos != 0 or length < shard.size
    headers = {"Range": f"bytes={pos}-{length - 1}"} if ranged else {}
    with network.stream("GET", shard.url, headers=headers) as response:
        response.raise_for_status()
        if response.url.scheme != "https":
            raise ValueError("A downloader redirect left HTTPS")
        etag = response.headers.get("etag", "").strip('"')
        algo, expected = shard.checksum.split(":")
        if algo in PARTS and etag != expected:
            raise ValueError(f"ETag changed for {shard.key}")
        if ranged and (
            response.status_code != 206
            or response.headers.get("content-range") != f"bytes {pos}-{length - 1}/{shard.size}"
        ):
            raise ValueError(f"Server did not confirm the requested range for {shard.key}")
        if (
            "content-length" in response.headers
            and int(response.headers["content-length"]) != length - pos
        ):
            raise ValueError(f"Server returned unexpected length for {shard.key}")
        with part.open("ab") as f:
            since_check = 0
            for block in response.iter_bytes(BLOCK):
                if pos + len(block) > length:
                    raise ValueError(f"Excess data for {shard.key}")
                budget.charge(len(block))
                f.write(block)
                pos += len(block)
                # A resumed transfer can start at an arbitrary byte offset.
                since_check += len(block)
                if since_check >= 256 * BLOCK:
                    f.flush()
                    budget.check(part.parent, length - pos)
                    since_check = 0
    if pos != length:
        raise httpx.ReadError("Incomplete transfer")
    return etag


def fetch(network, shard: Shard, root: Path, budget: Budget, *, length=None, retries=4):
    """Publish only verified objects. Interrupted writes remain available for resume."""
    path = on_disk(shard, root, length)
    length = shard.size if length is None else length
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _fetch(network, shard, path, budget, length, retries)


def _fetch(network, shard, path, budget, length, retries):
    if path.is_file() and receipt_path(path).is_file():
        return check_receipt(shard, path, length, rehash=True)
    part = path.with_name(path.name + ".partial")
    if path.exists():
        # A pre-staged local copy needs independent cryptographic verification.
        if length != shard.size:
            raise ValueError(f"Missing receipt for {shard.key}")
        result = verify(shard, path)
    else:
        for attempt in range(retries + 1):
            try:
                if part.exists() and part.stat().st_size == length:
                    # A fully written partial may have been interrupted just before verification.
                    if length < shard.size:
                        raise ValueError(f"Recheck or relocate the unverified partial {part}")
                    tag = None
                else:
                    tag = _stream(network, shard, part, length, budget)
                break
            except httpx.HTTPError as exc:
                if attempt == retries:
                    raise RuntimeError(
                        f"Failed to read {shard.key} ({type(exc).__name__})"
                    ) from None
                backoff = 2 ** (attempt + 1)
                if isinstance(exc, httpx.HTTPStatusError):
                    retry = exc.response.headers.get("retry-after", "")
                    backoff = min(300, max(backoff, int(retry) if retry.isdigit() else 0))
                time.sleep(backoff)
        result = verify(shard, part, length=length, etag=tag)
        part.replace(path)
    atomic_json(receipt_path(path), asdict(result))
    return result


def fetch_all(shards, root, budget: Budget, *, prefix=None, jobs=1):
    """Preflight an entire batch. Resuming never silently opts into more objects."""
    if not 1 <= jobs <= 8:
        raise ValueError("Use 1 to 8 transfer workers")
    root.mkdir(parents=True, exist_ok=True)
    plan = []
    total = 0
    for s in shards:
        length = min(prefix, s.size) if prefix is not None else s.size
        path = on_disk(s, root, length)
        part = path.with_name(path.name + ".partial")
        if not path.exists():
            remaining = length - (part.stat().st_size if part.exists() else 0)
            if remaining < 0:
                raise ValueError(f"Invalid partial for {s.key}")
            total += remaining
        plan.append((s, length))
    budget.check(root, total)
    with client() as network, ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = [
            pool.submit(fetch, network, s, root, budget, length=length) for s, length in plan
        ]
        try:
            for i, task in enumerate(as_completed(pending), 1):
                r = task.result()
                tag = "complete" if r.complete else "prefix"
                print(
                    f"[{i}/{len(plan)}] {r.key} {r.size:,} bytes ({tag}). Transferred {budget.transferred:,}",
                    flush=True,
                )
        finally:
            for task in pending:
                task.cancel()
