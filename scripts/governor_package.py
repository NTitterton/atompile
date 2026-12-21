"""Publish controller observations as one row group per measured launch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import governor_events as events
import governor_parts as material
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.transmission import governor_data as gd

replay = events.replay
CARD = Path("cards/governor.md")
DATA = Path("artifacts/experiments/governor")
ARCHIVE = "governor.json"
DEFAULT = Path("artifacts/tables/atompile")


def info(i, result, m):
    ctrl = m["controller"]
    return dict(
        offset=i,
        **result,
        interval_ps=ctrl["interval_ps"],
        speed_gain=ctrl["speed"],
        relative_gain=ctrl["relative"],
        pitch_ps=m["request"]["pitch_ps"],
        support_nn=m["request"]["support_nn"],
        contact_scale=m["request"]["scale"],
        **{
            name: m[name]
            for name in (
                "span_angstrom",
                "axial_angstrom",
                "clock",
                "ratio",
                "gain",
                "bias_torque_pn_nm",
                "target_driver_rad_ps",
                "drag_ev_ps",
                "stroke_angstrom",
                "ideal_work_ev",
                "readings",
                "action_sha256",
                "driver_inertia_ev_ps2",
                "follower_inertia_ev_ps2",
                "spring_ev_a2",
                "damping_ev_ps_a2",
                "mass_ev_ps2_a2",
            )
        },
    )


def table(name, values):
    n = len(values) - 1
    last = np.arange(n + 1) == n
    if (
        (*gd.SENSORS, *gd.OUTGOING) != replay.NAMES
        or values.shape != (n + 1, len(replay.NAMES))
        or values.dtype != np.float64
        or not np.isfinite(values).all()
        or n < 1
    ):
        raise ValueError("Unexpected measurement columns")
    columns = [
        pa.array([name] * (n + 1)),
        pa.array(np.arange(n + 1, dtype=np.int32)),
        pa.array(last),
    ]
    for key, data in zip(replay.NAMES, values.T, strict=True):
        dtype = gd.TABLE.field(key).type
        columns.append(pa.array(data, type=dtype, mask=last if key in gd.OUTGOING else None))
    return pa.Table.from_arrays(columns, schema=gd.TABLE)


def check(entry, values, path):
    record = path.info
    for key, expected in zip(replay.NAMES, values.T, strict=True):
        if key in path.state:
            actual = path.state[key]
        else:
            actual = path.action if key == "next_gain" else path.interval[key]
            expected = expected[:-1]
        if not np.array_equal(actual, expected):
            raise ValueError("Changed trace column")
    if record["action_sha256"] != entry["run"]["action_sha256"]:
        raise ValueError("Wrong action record")


def tables(scratch, trials):
    mp = scratch / "samples.parquet"
    ep = scratch / "episodes.parquet"
    metadata = []
    records = {}
    with pq.ParquetWriter(
        mp,
        gd.TABLE,
        compression="zstd",
        compression_level=6,
        use_dictionary=["id", "terminal", "next_gain", *gd.TICKS],
        use_byte_stream_split=[f.name for f in gd.TABLE if f.type == pa.float64()],
    ) as w:
        for i, (summary, values, entry) in enumerate(trials):
            row = info(i, summary, entry["run"])
            chunk = table(row["id"], values)
            check(entry, values, gd.decode(row, chunk))
            if row["id"] in records:
                raise ValueError("Duplicate trajectory")
            w.write_table(chunk, row_group_size=len(chunk))
            metadata.append(row)
            records[row["id"]] = entry
    if not metadata:
        raise ValueError("No controller paths")
    episodes = pa.Table.from_pylist(metadata)
    pq.write_table(episodes, ep, compression="zstd", compression_level=6)
    if pq.ParquetFile(ep).read(use_threads=False).to_pylist() != metadata:
        raise ValueError("Changed episode metadata")
    return metadata, records, ep, mp


def publish(a):
    protocol = replay.study.settings()
    source = Snapshot(a.snapshot, sha256=protocol["snapshot"])
    if a.dest.exists() or a.dest.is_symlink():
        raise FileExistsError("Choose a fresh directory")
    events.run(a.root, a.reports, True)
    summary = events.read(a.reports / events.REPORT)
    a.dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=a.dest.parent) as tmp:
        folder = Path(tmp)
        pkg = Package(folder / "dataset", link_large=False)
        rows, records, ep, mp = tables(folder, events.archive(a.root, a.reports))
        if any(row["readings"] != 4800 for row in rows) or len(rows) != 144:
            raise ValueError("Wrong number of control intervals")
        pkg.table("episodes", "train", ep, rows=len(rows))
        pkg.table("samples", "train", mp, rows=len(rows) * 4801)
        bodies = material.parts(a.snapshot, a.reports)
        counts = material.store(pkg, folder, bodies)
        for slug in (
            "catalog.json",
            "objects.csv",
            "Diamond_Machine_Parts.LICENSE",
            "reducer/protocol.json",
        ):
            key = "provenance/" + slug
            pkg.add(
                referenced(source.root, source.files, key), key, sha256=source.files[key]["sha256"]
            )
        for name, path in (
            ("plan.json", replay.study.PLAN),
            ("events.json", a.reports / events.REPORT),
            ("events.csv", a.reports / events.EVENTS),
            ("outcomes.json", a.reports / replay.measurements.REPORT),
        ):
            pkg.add(path, "provenance/" + name)
        raw = folder / "motions.json"
        atomic_json(raw, dict(plan=replay.inputs(a.reports)["plan"], motions=records))
        pkg.add(raw, "provenance/motions.json")
        pkg.finish(
            CARD,
            "AtomPile Governor",
            "episodes",
            dict(PARENT=source.sha256, TRACES=summary["manifest"]),
        )
        sha = digest(pkg.path / "manifest.json")
        receipt = verify(pkg.path, sha256=sha)
        db = gd.Library(pkg.path, sha256=sha)
        geometry = material.gg.Assembly(pkg.path, sha256=sha)
        material.match(geometry, bodies, exact=True)
        for original, (record, values, entry) in zip(
            db.episodes(), events.archive(a.root, a.reports), strict=True
        ):
            if original != info(original["offset"], record, entry["run"]):
                raise ValueError("Changed episode")
            geometry.pair(original)
            check(entry, values, db[original["id"]])
        if a.dest.exists() or a.dest.is_symlink():
            raise FileExistsError("Choose a fresh directory")
        pkg.path.rename(a.dest)
    return dict(
        **receipt,
        **counts,
        source=source.sha256,
        episodes=len(rows),
        samples=4801 * len(rows),
        actions=4800 * len(rows),
        steps=sum(row["steps"] for row in rows),
        events=digest(a.reports / events.REPORT),
        command=digest(Path(__file__)),
        reader=digest(Path(gd.__file__)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=replay.ROOT)
    p.add_argument("--snapshot", type=Path, default=DEFAULT)
    p.add_argument("--reports", type=Path, default=replay.REPORTS)
    p.add_argument("--dest", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=replay.REPORTS / ARCHIVE)
    args = p.parse_args()
    receipt = publish(args)
    if not args.out.exists():
        atomic_json(args.out, receipt)
    if events.read(args.out) != receipt:
        raise ValueError("Different archive")
    print(json.dumps(receipt))
