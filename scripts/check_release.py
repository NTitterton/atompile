"""Read a live local dataset with the same interface a consumer would use."""

import argparse
import gc
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path


def digest(path):
    """Allow the standalone reader to run with just the Datasets package."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def internal_split(name, split):
    """Return the source partition retained in the row, independent of its Hub role."""
    if split == "play" and name in ("design", "drive_revisions", "force_local", "force_cartesian"):
        return "train"
    if split == "diagnostic" and name in ("contacts_local", "contacts_file"):
        return "test"
    return split


def verify_files(root, expected_sha256=None):
    """Check all files and count actual Parquet rows before calling the streaming reader."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    manifest = root / "manifest.json"
    if expected_sha256 is not None and digest(manifest) != expected_sha256:
        raise ValueError("Different manifest digest")
    data = json.loads(manifest.read_bytes())
    if digest(root / "README.md") != data["readme_sha256"]:
        raise ValueError("Dataset card changed")
    counts = defaultdict(Counter)
    schemas = {}
    shards = set()
    for key, entry in data["files"].items():
        name = Path(key)
        path = root / name
        if name.is_absolute() or ".." in name.parts or str(name) != key:
            raise ValueError(f"Unexpected snapshot path {key}")
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Changed snapshot file {key}")
        if not key.startswith("data/"):
            continue
        if (
            len(name.parts) != 4
            or name.suffix != ".parquet"
            or name.parts[1:3] != (entry["config"], entry["split"])
        ):
            raise ValueError(f"Misplaced table {key}")
        with pq.ParquetFile(path) as table:
            config = entry["config"]
            schema = schemas.setdefault(config, table.schema_arrow)
            if not table.schema_arrow.equals(schema):
                raise ValueError(f"Inconsistent schema in {key}")
            rows = table.metadata.num_rows
            if "split" in schema.names:
                expected = internal_split(config, entry["split"])
                for batch in table.iter_batches(columns=["split"], use_threads=False):
                    values = batch.column(0)
                    if values.null_count or not pc.all(pc.equal(values, expected)).as_py():
                        raise ValueError(f"Incorrect row split in {key}, expected {expected}")
        if not rows or rows != entry["rows"]:
            raise ValueError(f"Unexpected number of rows in {key}")
        counts[config][entry["split"]] += rows
        shards.add(key)
    if not counts or {k: dict(v) for k, v in counts.items()} != data["counts"]:
        raise ValueError("Incorrect configuration or split row totals")
    actual = {str(p.relative_to(root)) for p in (root / "data").rglob("*.parquet")}
    if actual != shards:
        raise ValueError(f"Unlisted or missing data shards: {sorted(actual ^ shards)[:5]}")
    return data


def read_example(view):
    if sys.platform == "darwin":
        # Finish one physical fragment before releasing the iterator. Closing a
        # partially read Parquet fragment can block Arrow at process shutdown.
        first = view.shard(num_shards=view.num_shards, index=0).with_format("arrow")
        reader = first.iter(batch_size=512)
        example = None
        try:
            for batch in reader:
                if example is None and len(batch):
                    example = batch.slice(0, 1).to_pylist()[0]
        finally:
            reader.close()
        return example
    reader = iter(view)
    try:
        return next(reader, None)
    finally:
        reader.close()


def validate(root, expected_sha256=None):
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    options = {}
    if sys.platform == "darwin":
        # Keep the memory footprint bounded while draining the first shard.
        import pyarrow as pa
        import pyarrow.dataset as ds

        pa.set_io_thread_count(1)
        pa.set_cpu_count(1)
        options["fragment_scan_options"] = ds.ParquetFragmentScanOptions(pre_buffer=False)
    import datasets

    data = verify_files(root, expected_sha256)
    configs = datasets.get_dataset_config_names(str(root))
    if set(configs) != set(data["counts"]):
        raise ValueError(f"Missing configurations {configs}")
    for name in configs:
        views = datasets.load_dataset(str(root), name=name, streaming=True, **options)
        if set(views) != set(data["counts"][name]):
            raise ValueError(f"Different splits in {name}")
        for split, view in views.items():
            first = read_example(view)
            if not first:
                raise ValueError(f"Empty record {name}/{split}")
            expected = internal_split(name, split)
            if "split" in first and first["split"] != expected:
                raise ValueError("Incorrect split")
            print(f"{name}/{split} opened with {len(first)} columns", flush=True)
    gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--sha256", help="Expected manifest digest from a trusted receipt")
    args = p.parse_args()
    validate(args.root, args.sha256)
