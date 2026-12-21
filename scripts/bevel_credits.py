"""Extract only training scores for the simultaneous designer and tester game."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import bevel_play as play
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.fetch import digest
from nanollm.bevel import data, game, study

DEST = Path("examples/bevel/credits.parquet")


def extract():
    cfg = study.settings()
    rows, _, proof = play.records("training", cfg)

    class Archive:
        @staticmethod
        def batches(name, split, *, batch_size):
            if (name, split) != ("bearings", "train"):
                raise ValueError("Leaked selection or test measurement")
            for start in range(0, len(rows), batch_size):
                batch = data.encode(rows[start : start + batch_size], "training")
                yield from batch.to_batches()

    if game.CREDITS.exists():
        game.recover(Archive())
    grid = np.full((2592, 6, 2), np.nan)
    passed = np.zeros(grid.shape, bool)
    for row in rows:
        indices = (row["index"], row["case"], int(row["trial"]["load"] < 0))
        if np.isfinite(grid[indices]):
            raise ValueError("Repeated launch")
        grid[indices] = row["credit"]
        passed[indices] = not row["violations"]
    if not np.isfinite(grid).all() or len(rows) != grid.size or passed.sum() != 17621:
        raise ValueError("Incomplete training game")
    return pa.table(
        dict(
            index=np.repeat(np.arange(2592, dtype=np.int32), 12),
            case=np.tile(np.repeat(np.arange(6, dtype=np.int8), 2), 2592),
            direction=np.tile(np.array([1, -1], dtype=np.int8), 2592 * 6),
            credit=grid.ravel(),
            passed=passed.ravel(),
        ),
        metadata={
            "archive": proof["archive"],
            "protocol": study.PIN,
            "credit": "Nick Titterton, AtomPile Bevel. New data CC BY 4.0. Original drawing by Tom Moore, MIT.",
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--out", type=Path, default=DEST)
    args = p.parse_args()
    table = extract()
    if not args.verify:
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError("Choose a new dataset path")
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            file = Path(tmp) / "grades.parquet"
            pq.write_table(table, file, compression="zstd")
            file.rename(args.out)
    if not pq.ParquetFile(args.out).read().equals(table, check_metadata=True):
        raise ValueError("Wrong grades")
    print(args.out, len(table), args.out.stat().st_size, digest(args.out))


if __name__ == "__main__":
    main()
