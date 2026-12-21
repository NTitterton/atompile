"""Build an action-level observation table from v1 static scans and no motion data."""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import bank
from nanollm.gears import contact_fields as cf
from nanollm.gears.parts import OBSERVABLES
from nanollm.gears.surface import AXIAL, CLOCKS, DEVIATION, STEPS

CONFIG = Path("configs/contact-fields.json")
PIN = "a4056c32f372ea224548193086e2271e72e01a0868cfdfed0fd7e8b5ba4c4e4d"
DEST = Path("examples/drive/contact-fields.parquet")
REPORT = Path("reports/contact-fields.json")
ROOT = Path("artifacts/snapshots/v1/atompile")
TABLE = "gear_fields"


def recipe():
    if digest(CONFIG) != PIN:
        raise ValueError("Different contact study")
    spec = json.loads(CONFIG.read_bytes())
    cfg = spec["inputs"]
    if (
        cfg["table"] != TABLE
        or cfg["measures"] != list(cf.MEASURES)
        or cfg["phase_indices"] != list(cf.PHASES)
        or not np.array_equal(DEVIATION[list(cf.PHASES)], cfg["phase_teeth"])
        or STEPS != 12
        or cf.SHAPE != (10, 25, 13, 3)
    ):
        raise ValueError("Changed contact inputs")
    return spec


def vector(batch, name, n):
    data = batch.column(name)
    if data.null_count or (data.value_lengths().to_numpy() != n).any():
        raise ValueError("Malformed angular array")
    cells = data.flatten()
    if cells.null_count:
        raise ValueError("Incomplete angular values")
    return cells.to_numpy().reshape(len(batch), n)


def consume(b, split):
    """A field batch contains the axial scan for one mesh, tooth register and spacing."""
    if b.schema != bank.FIELDS or len(b) != len(AXIAL) or any(c.null_count for c in b.columns):
        raise ValueError("Expected a complete axial scan")
    key = b.column("mesh")[0].as_py()
    clock = b.column("clock")[0].as_py()
    x = b.column("span_id")[0].as_py()
    if key not in bank.GEARS[split] or clock not in CLOCKS or not 0 <= x < 25:
        raise ValueError("Unknown placement")
    a, d = (int(k[1:]) for k in key.split("-"))
    n = math.lcm(a, d) * STEPS
    fixed = dict(
        mesh=key,
        split=split,
        clock=clock,
        span_id=x,
        span_angstrom=float(cf.spans(key)[x]),
        driver_teeth=a,
        follower_teeth=d,
        driver=b.column("driver")[0].as_py(),
        follower=b.column("follower")[0].as_py(),
    )
    if (
        any(b.column(k).to_pylist() != [v] * len(b) for k, v in fixed.items())
        or b.column("axial_id").to_pylist() != list(range(len(AXIAL)))
        or not np.array_equal(b.column("axial_angstrom").to_numpy(), AXIAL)
        or not np.all(vector(b, "turn_teeth", n) == np.arange(n) / STEPS)
        or not np.all(vector(b, "error_teeth", len(DEVIATION)) == DEVIATION)
    ):
        raise ValueError("Wrong CAD or angular sampling")
    raw = np.stack(
        [
            vector(b, k, n * len(DEVIATION)).reshape(len(b), n, len(DEVIATION))[:, :, cf.PHASES]
            for k in OBSERVABLES
        ],
        axis=-1,
    )
    return (key, x, clock), (fixed["driver"], fixed["follower"]), raw


def build(source):
    grids = np.zeros((*cf.SHAPE, cf.WIDTH), np.int32)
    found = set()
    ids = {}
    counts = {}
    for split, meshes in bank.GEARS.items():
        counts[split] = dict(mountings=0, poses=0)
        if source.counts[TABLE][split] != len(meshes) * 975:
            raise ValueError("Incomplete static grid")
        for batch in source.batches(TABLE, split, batch_size=len(AXIAL)):
            address, origins, a = consume(batch, split)
            key, x, clock = address
            if address in found:
                raise ValueError("Duplicate atomic scan")
            found.add(address)
            for part, origin in zip(key.split("-"), origins, strict=True):
                if ids.setdefault(part, origin) != origin:
                    raise ValueError("Changed starting rotor")
            teeth = [int(t[1:]) for t in key.split("-")]
            grids[cf.PAIRS.index(key), x, :, CLOCKS.index(clock)] = cf.reduce(
                a, teeth[0] / teeth[1]
            )
            counts[split]["mountings"] += len(batch)
            counts[split]["poses"] += math.prod(a.shape[:-1])
        print(split, counts[split], flush=True)
    if len(found) != 750 or len(set(ids.values())) != 6:
        raise ValueError("Missing placements or CAD")
    return cf.Fields(grids), dict(
        config=PIN,
        parent=source.sha256,
        inputs=source.tables(TABLE),
        cad=dict(sorted(ids.items())),
        counts=counts,
        mountings=sum(r["mountings"] for r in counts.values()),
        poses=sum(r["poses"] for r in counts.values()),
        width=cf.WIDTH,
        files={Path(p).name: digest(Path(p)) for p in [__file__, cf.__file__]},
    )


def check(dest, record):
    info = json.loads(record.read_bytes())
    if (
        info["parent"] != recipe()["parent"]
        or info["config"] != PIN
        or info["mountings"] != 9750
        or info["width"] != cf.WIDTH
        or info["files"] != {Path(p).name: digest(Path(p)) for p in [__file__, cf.__file__]}
        or info["bytes"] != dest.stat().st_size
    ):
        raise ValueError("Unexpected contact receipt")
    return cf.Fields.load(dest, sha256=info["sha256"])


def save(root, dest, receipt, verify):
    if (
        any(p.resolve().is_relative_to(root.resolve()) for p in (dest, receipt))
        or dest.resolve() == receipt.resolve()
    ):
        raise ValueError("Keep outputs separate")
    if not verify and (dest.exists() or receipt.exists()):
        raise FileExistsError("Use new paths or --verify")
    source = Snapshot(root, sha256=recipe()["parent"])
    fields, records = build(source)
    if not verify:
        dest.parent.mkdir(parents=True, exist_ok=True)
        stream = io.BytesIO()
        pq.write_table(
            fields.table(),
            stream,
            compression="zstd",
            compression_level=8,
            use_dictionary=["mesh"],
            row_group_size=975,
        )
        with dest.open("xb") as fd:
            fd.write(stream.getvalue())
    records.update(bytes=dest.stat().st_size, sha256=digest(dest))
    if not verify:
        atomic_json(receipt, records)
    if json.loads(receipt.read_bytes()) != records or not np.array_equal(
        check(dest, receipt).data, fields.data
    ):
        raise ValueError("Different contact fields")
    print(records["poses"], records["bytes"], records["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--receipt", type=Path, default=REPORT)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    pa.set_cpu_count(1)
    save(args.snapshot, args.out, args.receipt, args.verify)
