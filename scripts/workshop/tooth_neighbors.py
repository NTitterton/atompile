"""Reproduce the training-only diagnostics for a single equal-mass tooth repair."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from atompile import neighbor_panels as s
from atompile.fetch import digest
from nanollm.workshop.motion_search import encode, src


def verify_table(path, words, delta):
    """Optional independent read of the training Parquet in Start Repairs."""
    import pyarrow.parquet as pq

    if (
        path.is_symlink()
        or path.stat().st_size != 1686119
        or digest(path) != s.settings()["training_table_sha256"]
    ):
        raise ValueError("Need the public train split of the Start Repairs trials")
    data = (
        pq.ParquetFile(path)
        .read(columns=["id", "action", "word", "passed"], use_threads=False)
        .to_pydict()
    )
    if (
        data["id"] != np.repeat(np.arange(s.game.TRAIN), s.game.G).tolist()
        or data["action"] != list(range(-1, 48)) * s.game.TRAIN
        or data["word"] != [name for w in words for name in s.game.edits(w)]
    ):
        raise ValueError("Changed training order")
    total = np.asarray([int(x, 16).bit_count() for x in data["passed"]], dtype=np.int64).reshape(
        len(words), 49
    )
    if not np.array_equal(total[:, 1:] - total[:, :1], delta):
        raise ValueError("Inconsistent training targets")
    print("training table", digest(path), len(data["id"]), "rows")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("record", "verify"))
    cli.add_argument("--train-parquet", type=Path)
    args = cli.parse_args()
    verify = args.phase == "verify"
    if s.DEV.is_symlink() or s.DEV.exists() != verify:
        raise ValueError("Record to a new file or verify the existing fit")
    words, delta, _ = s.training()
    signed = delta.sum(2)
    if args.train_parquet:
        verify_table(args.train_parquet, words, signed)
    report = s.development(words, signed)
    src.write_once(s.DEV, encode(report), verify)
    print(s.DEV, digest(s.DEV))
    for name, row in report["choices"].items():
        print(name, row["positive"], row["positive"] / len(words), row["signed"], flush=True)


if __name__ == "__main__":
    main()
