"""Independent, original ANI-2x release used for auditing the ColabFit view."""

from .catalog import Shard, Source

PAPER = Source(
    id="ani-2x-original",
    family="molecules",
    reader="ani-hdf5",
    license="cc-by-4.0",
    origin="https://zenodo.org/records/10108942",
    version="10.5281/zenodo.10108942",
    credit="K. Huddleston, R. Zubatyuk, J. Smith, A. Roitberg, O. Isayev, I. Pickering, C. Devereux and K. Barros. ANI-2x Release (2023).",
    role="reference",
)
OBJECT = Shard(
    PAPER,
    "ANI-2x-wB97X-631Gd.tar.gz",
    3705675413,
    "md5:cb1d9effb3d07fc1cc6ced7cd0b1e1f2",
    "https://zenodo.org/api/records/10108942/files/ANI-2x-wB97X-631Gd.tar.gz/content",
)


def identifiers(num, names):
    """Public zero-based structure identifiers from the ColabFit names field."""
    import re

    pattern = re.compile(r"ANI-2x-wB97X-631Gd__natoms_(\d{3})__ix_(\d+)")
    cols = []
    for n, row in zip(num, names, strict=True):
        found = sorted({(int(m[1]), int(m[2])) for s in (row or []) if (m := pattern.fullmatch(s))})
        if any(p != n for p, _ in found):
            raise ValueError("ANI reference and structure sizes disagree")
        cols.append([i for _, i in found])
    return cols


def locate(inventory, data, raw, output):
    """Retrieve all original record numbers from previously checksum-verified raw files."""
    import tempfile
    from collections import Counter
    from pathlib import Path

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from . import index
    from .catalog import Catalog
    from .fetch import atomic_json, check_receipt, digest, on_disk

    if output.exists():
        raise FileExistsError(output)
    meta, tables, _ = index.inventory(inventory)
    shards = {s.token: s for s in Catalog.load().shards}
    quality = data / "quality" / "manifest.json"
    checked = index.load(quality)
    if checked["inventory"] != meta["inventory_sha256"]:
        raise ValueError("Wrong inventory")
    result = dict(
        inventory=meta["inventory_sha256"],
        quality=digest(quality),
        objects={},
        code=digest(Path(__file__)),
    )
    counts = Counter()
    all_ids = Counter()
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp) / "links"
        directory.mkdir()
        for r in tables:
            if r["source"] != "ani2x":
                continue
            frame = data / r["frame_file"]
            token = r["lock_id"]
            ref = checked["raw_replay"][token]
            path = on_disk(shards[token], raw)
            if (
                digest(frame) != r["frame_sha256"]
                or check_receipt(shards[token], path, rehash=True).sha256 != ref["sha256"]
            ):
                raise ValueError("Changed ANI-2x table or raw input")
            subset = pq.ParquetFile(frame).read(
                columns=["source_row", "n_atoms", "configuration"], use_threads=False
            )
            targets = subset["source_row"].to_numpy()
            if len(targets) != ref["rows"] or targets[0] < 0 or (np.diff(targets) <= 0).any():
                raise ValueError("Missing ANI-2x frames")
            offset = 0
            references = []
            for batch in pq.ParquetFile(path).iter_batches(
                16384, columns=["names", "configuration_id"], use_threads=False
            ):
                lo, hi = np.searchsorted(targets, [offset, offset + len(batch)])
                take = batch.take(pa.array(targets[lo:hi] - offset))
                if (
                    not subset["configuration"]
                    .slice(lo, hi - lo)
                    .combine_chunks()
                    .equals(take["configuration_id"])
                ):
                    raise ValueError("ANI-2x configuration mismatch")
                sizes = subset["n_atoms"].slice(lo, hi - lo).to_pylist()
                ids = identifiers(sizes, take["names"].to_pylist())
                references.extend(ids)
                counts.update(len(row) for row in ids)
                all_ids.update((n, i) for n, row in zip(sizes, ids, strict=True) for i in row)
                offset += len(batch)
            if len(references) != len(targets):
                raise ValueError("Incomplete name replay")
            out = directory / (token[:16] + ".parquet")
            values = pa.array(references, type=pa.list_(pa.int64()))
            pq.write_table(
                subset.drop(["configuration"]).append_column("original", values),
                out,
                compression="zstd",
            )
            result["objects"][token] = dict(
                source=r["object"],
                sha256=digest(out),
                rows=len(targets),
                frame_sha256=r["frame_sha256"],
            )
            if len(result["objects"]) % 20 == 0:
                print(len(result["objects"]), counts, flush=True)
        info = {}
        for (n, k), amount in all_ids.items():
            g = info.setdefault(n, dict(minimum=k, maximum=k, distinct=0, repeats=0))
            g["minimum"] = min(g["minimum"], k)
            g["maximum"] = max(g["maximum"], k)
            g["distinct"] += 1
            g["repeats"] += amount - 1
        if not info or sum(counts.values()) != checked["isolated"]["ani2x"]["rows"]:
            raise ValueError("Missing original locators")
        result.update(names_per_structure=dict(counts), groups=dict(sorted(info.items())))
        atomic_json(directory / "manifest.json", result)
        directory.rename(output)
    return result
