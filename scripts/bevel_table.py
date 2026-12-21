"""Compute direct nonbonded contact curves for both supports."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from atompile.fetch import digest
from nanollm.bevel import dynamics as dyn
from nanollm.bevel import geometry as g
from nanollm.bevel import shafts


def main(out, verify):
    s = g.assembly()
    pair = dyn.Support(dyn.measured(s.drive), dyn.measured(s.output))
    if verify:
        old = shafts.load(out)
    else:
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        out.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            path = Path(tmp) / "angles.parquet"
            pq.write_table(shafts.table(pair), path, compression="zstd", row_group_size=dyn.NODES)
            old = shafts.load(path, sha256=digest(path))
            path.rename(out)
    maximum = max(float(abs(getattr(pair, k) - getattr(old, k)).max()) for k in ("drive", "output"))
    if not np.isfinite(maximum) or maximum > 1.0e-8:
        raise ValueError("Check geometry, potential and precision")
    print(2 * dyn.NODES, maximum, old.bound(), digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=shafts.TABLE)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    main(args.out, args.verify)
