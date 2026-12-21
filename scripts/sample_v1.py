"""Read three checked rows per selected edition from public AtomPile or a local snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import download_v1

# SHA-256 over the first three complete rows in the first v1 shard, in file order.
SAMPLES = {
    "preferences": (
        "assembly",
        "train",
        "95d3be1ab39e69baac50f081795f08c9045e969ad0e591ac366eb6a9c588b245",
    ),
    "sft": (
        "machines",
        "train",
        "0b4f63c8af4cfbbb2f74c732958425d7d0185a6e51d930e3620484240b73ed86",
    ),
    "machines": (
        "machine_prompts",
        "test",
        "de4b405e300f575b78dd6d4f5bdbcd703e01c2a62000877f40ca033a48fffbbd",
    ),
    "carbon": (
        "carbon_forces",
        "test",
        "1a3a5def68b4be0ecc027ac304df470e86d28ae7e8293db7fbd648b0265282c6",
    ),
    "atompile": (
        "tasks_aligned",
        "test",
        "caceb62b22b3cc545fabd9214d94c04d23a69a72ca99737b519012388b441d76",
    ),
}


def sample(edition, root=None):
    import pyarrow.parquet as pq

    table, split, expected = SAMPLES[edition]
    first = {
        "preferences": "assembly-0000.parquet",
        "sft": "machines-0000.parquet",
        "machines": "test.parquet",
        "carbon": "part-00000.parquet",
        "atompile": "0000.parquet",
    }[edition]
    key = f"data/{table}/{split}/{first}"
    if root is None:
        from huggingface_hub import HfFileSystem

        ready, _ = download_v1.inventory()
        ref = ready[edition]
        stream = HfFileSystem(token=False).open(
            f"datasets/{ref['repo_id']}/{key}",
            mode="rb",
            revision=ref["revision"],
            block_size=2**21,
        )
    else:
        stream = (root / edition / key).open("rb")
    # Only read one batch. Avoid fetching further row groups or starting background I/O.
    with stream, pq.ParquetFile(stream, pre_buffer=False) as shard:
        rows = next(shard.iter_batches(batch_size=3, use_threads=False)).to_pylist()

    raw = json.dumps(rows, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    if len(rows) != 3 or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected v1 rows in {edition}/{table}/{split}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("editions", nargs="*", metavar="EDITION", help=", ".join(SAMPLES))
    parser.add_argument("--root", type=Path, help="Use local v1 Parquet files instead of the Hub")
    parser.add_argument("--jsonl", action="store_true", help="Print all fields in the checked rows")
    args = parser.parse_args()
    names = list(dict.fromkeys(args.editions)) or list(SAMPLES)
    if not set(names) <= SAMPLES.keys():
        parser.error("Choose from " + ", ".join(SAMPLES))
    for name in names:
        rows = sample(name, args.root)
        if args.jsonl:
            for row in rows:
                print(json.dumps(dict(edition=name, row=row), allow_nan=False))
        else:
            table, split, _ = SAMPLES[name]
            print(
                name, table, split, len(rows), "rows verified,", len(rows[0]), "columns", flush=True
            )


if __name__ == "__main__":
    main()
