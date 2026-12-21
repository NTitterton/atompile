"""Count minimum element-pair separations by source and split, including periodic images."""

from __future__ import annotations

import argparse
import csv
import ctypes
import gzip
import hashlib
import io
import json
import subprocess
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from contact_coverage import arrays

from atompile.fetch import atomic_json, digest
from atompile.index import batch_keys
from atompile.records import SYMBOLS
from atompile.snapshot import Snapshot
from atompile.stream import frame_batches

SOURCE = Path(__file__).resolve()
C_FILE = SOURCE.with_suffix(".c")
SPLITS = ("train", "validation", "test", "audit", "fit")
BINS = ("0_5", "1", "1_5", "2", "2_5", "3", "4", "far")
FIELDS = ("frames", "force", "first", "source_first")
HEADER = ("split", "source", "a", "b", *(f"{k}_{b}" for k in FIELDS for b in BINS))
WIDTH = len(SYMBOLS)
SHAPE = (WIDTH, WIDTH, len(FIELDS), len(BINS))


@contextmanager
def kernel():
    with tempfile.TemporaryDirectory(prefix="atompile-separation-") as build:
        path = Path(build) / "separations.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O3",
                "-fPIC",
                "-ffp-contract=off",
                "-shared",
                str(C_FILE),
                "-lm",
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(path)).separations
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int] + [
            np.ctypeslib.ndpointer(dtype=t, ndim=n, flags="C_CONTIGUOUS")
            for t, n in (
                (np.int32, 1),
                (np.int16, 1),
                (np.float64, 2),
                (np.uint8, 2),
                (np.float64, 3),
                (np.uint8, 2),
                (np.int64, 4),
            )
        ]
        yield fn


def blank():
    return np.zeros(SHAPE, dtype=np.int64)


def measure(fn, counts, data, flags):
    lengths, z, pos, pbc, cells = data
    n, m = len(lengths), len(z)
    if (
        not 0 < n <= 32768
        or not 0 < m < 2**31
        or WIDTH != 119
        or SHAPE != (119, 119, 4, 8)
        or z.ndim != 1
        or z.dtype.kind not in "iu"
        or z.min() < 1
        or z.max() >= WIDTH
        or counts.shape != SHAPE
        or not counts.flags.writeable
        or counts.dtype != np.int64
        or lengths.shape != (n,)
        or lengths.dtype.kind not in "iu"
        or lengths.min() < 1
        or lengths.sum() != m
        or cells.shape != (n, 3, 3)
        or not np.isfinite(cells).all()
        or pos.shape != (m, 3)
        or not np.isfinite(pos).all()
        or pbc.shape != (n, 3)
        or flags.shape != (n, 3)
        or not np.array_equal(flags, flags.astype(bool))
        or not np.array_equal(pbc, pbc.astype(bool))
    ):
        raise ValueError("Malformed structure, flags or histogram buffer")
    offsets = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(lengths, out=offsets[1:])
    status = fn(
        n,
        m,
        offsets,
        np.ascontiguousarray(z, np.int16),
        np.ascontiguousarray(pos, np.float64),
        np.ascontiguousarray(pbc, np.uint8),
        np.ascontiguousarray(cells, np.float64),
        np.ascontiguousarray(flags, np.uint8),
        counts,
    )
    if status:
        raise ValueError(f"Invalid image search inputs, status {status}")


def examples(snapshot):
    """Deduplicate only the physical inputs used for fitting. Do not count epochs."""
    seen = set()
    for config, role, field in (
        ("science_examples", "train", "frames"),
        ("force_frames", "train", "frame"),
        ("force_frames", "play", "frame"),
    ):
        for b in snapshot.batches(config, role, columns=[field], batch_size=1024):
            items = pc.list_flatten(b[field]) if field == "frames" else b[field]
            rows = pa.RecordBatch.from_struct_array(items)
            hashes, _, splits, _ = batch_keys(rows)
            if set(splits) != {"train"}:
                raise ValueError("Fit geometry assigned outside training")
            keep = []
            for h in hashes:
                token = h.tobytes()
                keep.append(token not in seen)
                seen.add(token)
            if any(keep):
                yield rows.filter(pa.array(keep))


def emit(counts, split, source):
    for a, b in zip(*np.where(counts[:, :, 0].sum(axis=2) > 0), strict=True):
        if a > b or a == 0:
            raise ValueError("Asymmetric element ordering")
        yield [split, source, SYMBOLS[a], SYMBOLS[b], *map(int, counts[a, b].ravel())]


def census(snapshot, split, fn, batch_size):
    fitting = split == "fit"
    batches = (
        examples(snapshot)
        if fitting
        else frame_batches(
            snapshot.root, split=split, batch_size=batch_size, sha256=snapshot.sha256
        )
    )
    source = None
    seen = set()
    output = []
    totals = Counter()
    counts = blank()
    for b in batches:
        name = "fitting" if fitting else b["source"][0].as_py()
        if not fitting and not pc.all(pc.equal(b["source"], name)).as_py():
            raise ValueError("Mixed source batch")
        if name != source:
            if source is not None:
                output.extend(emit(counts, split, source))
                print(split, source, dict(totals), flush=True)
                counts.fill(0)
            if name in seen:
                raise ValueError("Source order changed")
            seen.add(name)
            source = name
        data = arrays(b)
        if fitting:
            flags = np.zeros((len(b), 3), dtype=np.uint8)
        else:
            flags = np.column_stack(
                [
                    v.to_numpy(zero_copy_only=False)
                    for v in (pc.is_valid(b["force_origin"]), b["first"], b["first_within_source"])
                ]
            )
        measure(fn, counts, data, flags)
        totals.update(
            frames=len(b),
            sites=len(data[1]),
            force=int(flags[:, 0].sum()),
            first=int(flags[:, 1].sum()),
            source_first=int(flags[:, 2].sum()),
        )
    if not seen:
        raise ValueError("No frames")
    output.extend(emit(counts, split, source))
    return sorted(output), dict(totals)


def encode(rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HEADER)
    w.writerows(rows)
    return buf.getvalue().encode("utf8")


def pin(snapshot):
    files = [SOURCE, C_FILE, SOURCE.with_name("contact_coverage.py")]
    return dict(parent=snapshot.sha256, scripts={p.name: digest(p) for p in files})


def check(out, split, spec):
    table = out / f"{split}.csv.gz"
    info = json.loads((out / f"{split}.json").read_bytes())
    data = gzip.decompress(table.read_bytes())
    if (
        info.get("spec") != spec
        or info.get("split") != split
        or info.get("csv_sha256") != hashlib.sha256(data).hexdigest()
    ):
        raise ValueError("Changed scan configuration or measurements")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=["fit", "audit", "validation", "test", "train"],
    )
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--out", type=Path, default=Path("runs/separations"))
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.snapshot.resolve()):
        p.error("Use separate output folders")
    pa.set_cpu_count(1)
    src = Snapshot(a.snapshot, sha256=a.sha256)
    a.out.mkdir(exist_ok=True, parents=True)
    spec = pin(src)
    with kernel() as fn:
        for split in a.splits:
            stamp = a.out / f"{split}.json"
            if not stamp.exists():
                rows, stats = census(src, split, fn, a.batch)
                blob = encode(rows)
                table = a.out / f"{split}.csv.gz"
                with (
                    table.open("wb") as stream,
                    gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as f,
                ):
                    f.write(blob)
                atomic_json(
                    stamp,
                    dict(
                        spec=spec,
                        split=split,
                        rows=len(rows),
                        totals=stats,
                        csv_sha256=hashlib.sha256(blob).hexdigest(),
                    ),
                )
            print(split, "verified", check(a.out, split, spec)["totals"], flush=True)
